from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    import certifi
except ModuleNotFoundError:
    certifi = None


COACH_EVIDENCE_SCHEMA = "p-shot-coach-evidence-1"
COACH_DECISION_SCHEMA = "p-shot-coach-decision-1"
FORBIDDEN_CLAIMS = (
    "标准动作",
    "完美姿势",
    "一定",
    "导致",
    "没有发力",
    "力量没有传到",
    "受伤风险",
)
USER_CONTEXT_OPTIONS = {
    "shot_distance": {"UNKNOWN": "不确定", "MID_RANGE": "中距离", "THREE_POINT": "三分"},
    "concern": {
        "UNSPECIFIED": "还没说明",
        "CHECK_ONLY": "没明显不舒服，只想检查",
        "CONSISTENCY": "命中不稳定",
        "RANGE": "投不远 / 感觉费力",
        "DIRECTION": "左右方向不稳",
        "COMFORT": "动作感觉别扭",
    },
}


class CoachAgentError(RuntimeError):
    pass


class CoachAgentConfigurationError(CoachAgentError):
    pass


def load_local_env(path: Path) -> None:
    """Load simple KEY=VALUE secrets without overriding the process environment."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            os.environ.setdefault(key, value)


def coach_agent_status() -> dict[str, Any]:
    return {
        "configured": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
        "provider": "deepseek",
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        "input_mode": "structured_evidence",
        "media_ready": True,
    }


def validate_evidence_package(evidence: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(evidence, dict):
        raise ValueError("证据包必须是 JSON 对象")
    encoded = json.dumps(evidence, ensure_ascii=False)
    if len(encoded) > 100_000:
        raise ValueError("证据包过大")
    if evidence.get("schema_version") != COACH_EVIDENCE_SCHEMA:
        raise ValueError("证据包版本不受支持")
    facts = evidence.get("facts")
    candidates = evidence.get("eligible_findings")
    media = evidence.get("media_evidence", [])
    if not isinstance(facts, list) or not isinstance(candidates, list) or not isinstance(media, list):
        raise ValueError("证据包字段格式错误")
    if len(facts) > 50 or len(candidates) > 10 or len(media) > 12:
        raise ValueError("证据包项目过多")
    fact_ids: set[str] = set()
    for fact in facts:
        fact_id = fact.get("id") if isinstance(fact, dict) else None
        if not isinstance(fact_id, str) or not re.fullmatch(r"[a-z0-9_.-]{1,64}", fact_id):
            raise ValueError("证据事实缺少有效编号")
        fact_ids.add(fact_id)
    if len(fact_ids) != len(facts):
        raise ValueError("证据事实编号重复")
    user_context = evidence.get("user_context")
    if user_context is not None:
        if not isinstance(user_context, dict) or set(user_context) != set(USER_CONTEXT_OPTIONS):
            raise ValueError("用户背景字段格式错误")
        for field, options in USER_CONTEXT_OPTIONS.items():
            item = user_context.get(field)
            if not isinstance(item, dict) or item.get("label") != options.get(item.get("code")):
                raise ValueError("用户背景包含未知选项")
    candidate_codes: set[str] = set()
    for candidate in candidates:
        code = candidate.get("code") if isinstance(candidate, dict) else None
        refs = candidate.get("evidence_refs") if isinstance(candidate, dict) else None
        if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", code):
            raise ValueError("候选结论缺少有效编号")
        if not isinstance(refs, list) or not refs or any(ref not in fact_ids for ref in refs):
            raise ValueError("候选结论引用了不存在的证据")
        if not set(refs) - {"release_event"}:
            raise ValueError("候选结论缺少动作事实引用")
        candidate_codes.add(code)
    if len(candidate_codes) != len(candidates):
        raise ValueError("候选结论编号重复")
    return evidence


def validate_decision(decision: dict[str, Any], evidence: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(decision, dict) or decision.get("schema_version") != COACH_DECISION_SCHEMA:
        raise ValueError("Agent 返回了不受支持的结果格式")
    status = decision.get("status")
    if status not in {"USE_CANDIDATE", "NO_SUPPORTED_ISSUE", "WITHHELD"}:
        raise ValueError("Agent 返回了未知状态")
    candidates = {item["code"]: item for item in evidence["eligible_findings"]}
    selected_code = decision.get("selected_code")
    if status == "USE_CANDIDATE" and selected_code not in candidates:
        raise ValueError("Agent 选择了规则层未提供的结论")
    if status != "USE_CANDIDATE" and selected_code is not None:
        raise ValueError("拒答或无问题状态不能携带候选结论")

    fact_ids = {item["id"] for item in evidence["facts"]}
    refs = decision.get("evidence_refs")
    if not isinstance(refs, list) or any(ref not in fact_ids for ref in refs):
        raise ValueError("Agent 引用了不存在的证据")
    if status != "WITHHELD" and not refs:
        raise ValueError("Agent 结论缺少证据引用")
    if status == "USE_CANDIDATE":
        direct_refs = set(candidates[selected_code]["evidence_refs"]) - {"release_event"}
        if not set(refs).intersection(direct_refs):
            raise ValueError("Agent 结论没有引用候选项的直接证据")

    limits = {
        "title": 60,
        "observation": 320,
        "interpretation": 320,
        "cue": 200,
        "withheld_reason": 200,
    }
    for field, limit in limits.items():
        value = decision.get(field)
        if field == "withheld_reason" and status != "WITHHELD" and value is None:
            continue
        required = field != "withheld_reason" or status == "WITHHELD"
        if not isinstance(value, str) or (required and not value.strip()) or len(value) > limit:
            raise ValueError(f"Agent 字段 {field} 不合格")
        if "<" in value or ">" in value:
            raise ValueError("Agent 文案包含不允许的标记")
    combined = " ".join(str(decision.get(field) or "") for field in limits)
    if ("不能" + "代表") in combined:
        raise ValueError("请直接说明这次拍到的动作或测量条件")
    if any(phrase in combined for phrase in FORBIDDEN_CLAIMS):
        raise ValueError("Agent 文案超出了单球证据允许的表达强度")
    if status == "WITHHELD":
        cue = decision["cue"]
        technique_changes = ("放慢", "加快", "提前", "推迟", "屈膝", "伸臂", "抬球", "压腕", "起身", "下沉", "出手点")
        capture_actions = ("拍", "录", "机位", "回看", "看清", "证据")
        if any(phrase in cue for phrase in technique_changes) or not any(phrase in cue for phrase in capture_actions):
            raise ValueError("证据不足时不能给动作修改建议，只能建议补充观察")

    source_numbers = set(re.findall(r"-?\d+(?:\.\d+)?", json.dumps(evidence, ensure_ascii=False)))
    output_numbers = set(re.findall(r"-?\d+(?:\.\d+)?", combined))
    if not output_numbers.issubset(source_numbers):
        raise ValueError("Agent 文案出现了证据包中不存在的数值")
    return decision


def _system_prompt() -> str:
    return """你是 P-SHOT 单次投篮教练解释器。输入只包含视觉系统已经测得并通过规则资格检查的证据。
你不能重新测量、修改帧号或数值，也不能新增 eligible_findings 之外的动作问题。
user_context 是用户自己提供的投篮距离和目标，只能帮助理解场景、排序已合格候选和调整措辞，不能证明候选动作问题，也不能用来编造命中原因。单球不能回答长期命中稳定性或左右偏向，也不能测肌肉力量。用户选择“没明显不舒服，只想检查”且没有合格问题时，应明确建议保持，不要为了风格强行改动作。
先判断候选结论是否真的被直接证据支持；可以选择一个候选、判为没有证据充分的问题，或在证据矛盾时拒答。
围绕这一球说话，不必每句以“本次观察到”开头；不推断长期习惯、命中因果、肌肉力量、伤病或唯一正确姿势。
“下沉蓄力”等相位名是算法标签，不等于已从原画确认练习类型或腿部发力；未提供练习类型时，不要把专项练习写成常规站立投篮。无明确问题时，建议只保持可见的出手节奏，不要求维持某种腿部动作。
只使用输入中存在的阿拉伯数字；evidence_refs 只能填写 facts 中的 id。选择候选问题时，必须引用该候选的动作事实；release_event 只说明离手时刻，单独引用它不能说明停顿、举球先后或动作连贯。
cue 只写站上场就能尝试的一件事。看哪一帧写在 observation，成组比较和记录放在练习说明。动作连贯时可直接写“保持现在的出手节奏”。
产品永久禁止系统记录口吻。只描述球员动作、可能含义和下一球怎么试；不要汇报内部检查流程。不得写“关键时序”“逐项核对”“反向重启”“当前资格”“有效观测”“尚未形成判断”。保留必要帧号和数值，并用日常语言解释它们，不把专业准确性换成含糊套话。
把标题、观察、解释和建议写成一段有先后关系的反馈，不要各说各话。标题不用帧号、角度或英文术语；观察先用日常语言说动作顺序，数字只在确实帮助理解时使用。解释不要重复观察；有依据的可能原因用“可能”表达，没有可支持的原因就说明需再观察，不编造因果。建议只给一个简短、可执行的动作提示，不附一串否定句。
直接写观察对象、测量条件和下一球的建议。直接说明观察范围，避免用对照句式纠正读者。必要的限制用一句普通的话说明，数值含义和研究范围放在对应解释里。证据不足时明确保留原动作及需要再看什么，不为显得肯定而编造问题。
输入中的禁止推断项是写作约束，无需在每条 interpretation 末尾复述“不能判断命中或长期习惯”。页面另有常驻的观察范围。interpretation 回答这段动作为什么值得试着调整或保留，最多两句；没有可支持的原因时，直接说明下一步要比较什么。observation 只说动作；cue 只留一条短提示。口吻示例：“这段等待可能让出手前多一次调整，可以试着连起来，比较哪种更顺手。”或“保持现在的节奏，再看看接下来几球是否同样顺手。”示例不提供额外事实，不能照搬到不符合的动作上。
只有 USE_CANDIDATE 可以建议改变动作。WITHHELD 时不得要求放慢、加快、提前或改变屈膝、抬球、伸臂，只能说先不改动作，并说明应该怎样补拍或回看证据。
不要引入证据和候选中没有的技术概念，即使是否定它也不要写。
严格输出 JSON，不要 Markdown。字段固定为：
schema_version, status, selected_code, title, observation, interpretation, cue, evidence_refs, withheld_reason。
schema_version 必须逐字填写 p-shot-coach-decision-1。
status 只能是 USE_CANDIDATE、NO_SUPPORTED_ISSUE、WITHHELD。
NO_SUPPORTED_ISSUE 或 WITHHELD 时 selected_code 必须为 null；非拒答时 withheld_reason 为空字符串。
下面示例仅适用于 pre_release_motion_pause 和 late_ball_lift_sequence 都已完成观察、均未发现对应问题的输入。只检查了离手时刻，或上述动作没看清时，不得照抄。事实和结论必须按实际输入重新选择，evidence_refs 对应实际使用的 facts。格式示例：{"schema_version":"p-shot-coach-decision-1","status":"NO_SUPPORTED_ISSUE","selected_code":null,"title":"先保持现在的出手节奏","observation":"起身到出手没有明显停顿，也没看到身体先起身、球到最后才跟上的情况。","interpretation":"先保留这次的节奏，再看看接下来几球是否同样顺手。","cue":"保持现在的出手节奏。","evidence_refs":["pre_release_motion_pause","late_ball_lift_sequence"],"withheld_reason":""}"""


def _post_with_windows_curl(url: str, body: bytes, api_key: str, timeout: int) -> dict[str, Any]:
    curl = shutil.which("curl.exe")
    if not curl:
        raise CoachAgentError("DeepSeek HTTPS 连接失败，且系统 curl 不可用")
    body_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as body_file:
            body_path = Path(body_file.name)
            body_file.write(body)
        completed = subprocess.run(
            [
                curl, "--silent", "--show-error", "--fail-with-body",
                "--max-time", str(timeout), "--request", "POST",
                "--header", "@-", "--data-binary", f"@{body_path}", url,
            ],
            input=(
                f"Authorization: Bearer {api_key}\n"
                "Content-Type: application/json\n"
                "User-Agent: P-SHOT-Coach/1.0\n"
            ).encode("utf-8"),
            capture_output=True,
            timeout=timeout + 5,
        )
        if completed.returncode:
            raise CoachAgentError(f"DeepSeek 系统连接失败（curl {completed.returncode}）")
        return json.loads(completed.stdout.decode("utf-8"))
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        raise CoachAgentError(f"DeepSeek 系统连接返回异常：{type(exc).__name__}") from None
    finally:
        if body_path is not None:
            body_path.unlink(missing_ok=True)


def request_coach_decision(evidence: dict[str, Any]) -> dict[str, Any]:
    evidence = validate_evidence_package(evidence)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise CoachAgentConfigurationError("DeepSeek API Key 尚未配置")
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip() or "deepseek-flash"
    timeout = max(10, min(180, int(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "90"))))
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": "请根据以下 JSON 证据包生成教练结论：\n" + json.dumps(evidence, ensure_ascii=False)},
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
        "max_tokens": 1200,
        "thinking": {"type": "disabled"},
    }, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "P-SHOT-Coach/1.0",
        },
        method="POST",
    )
    try:
        ssl_context = ssl.create_default_context(cafile=certifi.where()) if certifi else None
        with urllib.request.urlopen(request, timeout=timeout, context=ssl_context) as response:
            payload = json.loads(response.read(1_000_000).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise CoachAgentError(f"DeepSeek 服务返回 HTTP {exc.code}") from None
    except urllib.error.URLError as exc:
        if os.name == "nt":
            payload = _post_with_windows_curl(f"{base_url}/chat/completions", body, api_key, timeout)
        else:
            raise CoachAgentError(f"DeepSeek 服务暂时不可用：{type(exc).__name__}") from None
    except (TimeoutError, json.JSONDecodeError) as exc:
        raise CoachAgentError(f"DeepSeek 服务暂时不可用：{type(exc).__name__}") from None
    try:
        content = payload["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
        decision = json.loads(content)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        raise CoachAgentError("DeepSeek 没有返回可验证的 JSON 结论") from None
    if decision.get("status") == "WITHHELD":
        decision["cue"] = "保持原动作，用固定机位从投篮手一侧拍全准备到落地。"
    return {
        "status": "APPLIED",
        "provider": "deepseek",
        "model": model,
        "decision": validate_decision(decision, evidence),
        "usage": payload.get("usage") or {},
    }
