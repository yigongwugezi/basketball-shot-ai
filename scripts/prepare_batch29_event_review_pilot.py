#!/usr/bin/env python3
"""Freeze and materialize a small, source-separated Batch29 event review pilot."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path


DEFAULT_MANIFEST = Path(
    r"local/data/research_intake/bilibili_2026-09-12_batch29"
    r"\manifests\clip_candidate_manifest.csv"
)
DEFAULT_FFMPEG = Path(r"ffmpeg")
BURNED_BV = {"BV1854y1U7N1"}
LIMITS = {"train": 4, "development": 6}
MIN_PEAK_SEPARATION_S = 10.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_candidates(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [
        row
        for row in rows
        if row["materialized_for_review"].lower() == "true"
        and row["split"] in LIMITS
        and row["bv"] not in BURNED_BV
    ]


def select_source_balanced(rows: list[dict]) -> list[dict]:
    """Round-robin parent sessions, then take the strongest time-distinct clips."""
    by_source: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_source[(row["split"], row["source_group"])].append(row)

    selected: list[dict] = []
    for (split, source_group), source_rows in sorted(by_source.items()):
        by_parent: dict[str, list[dict]] = defaultdict(list)
        for row in source_rows:
            by_parent[row["parent_path"]].append(row)
        queues = []
        for parent, parent_rows in sorted(by_parent.items()):
            ranked = sorted(
                parent_rows,
                key=lambda row: (-float(row["proposal_score"]), float(row["peak_sec"]), row["clip_id"]),
            )
            kept: list[dict] = []
            for row in ranked:
                peak = float(row["peak_sec"])
                if all(abs(peak - float(old["peak_sec"])) >= MIN_PEAK_SEPARATION_S for old in kept):
                    kept.append(row)
            queues.append((parent, kept))

        source_pick: list[dict] = []
        cursor = 0
        while len(source_pick) < LIMITS[split] and any(cursor < len(queue) for _, queue in queues):
            for _, queue in queues:
                if cursor < len(queue) and len(source_pick) < LIMITS[split]:
                    source_pick.append(queue[cursor])
            cursor += 1
        if len(source_pick) != LIMITS[split]:
            raise ValueError(f"Insufficient distinct candidates for {split}/{source_group}: {len(source_pick)}")
        selected.extend(source_pick)
    return sorted(selected, key=lambda row: (row["split"], row["source_group"], row["bv"], float(row["peak_sec"])))


def materialize(selected: list[dict], output: Path, ffmpeg: Path) -> list[dict]:
    videos = output / "videos"
    videos.mkdir(parents=True)
    review_rows = []
    for index, source in enumerate(selected, start=1):
        parent = Path(source["parent_path"])
        if not parent.is_file():
            raise FileNotFoundError(parent)
        dst = videos / f"{index:03d}_{source['clip_id']}.mp4"
        start = float(source["start_sec"])
        duration = float(source["end_sec"]) - start
        subprocess.run(
            [
                str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{start:.6f}", "-i", str(parent), "-t", f"{duration:.6f}",
                "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "20", "-c:a", "aac", "-movflags", "+faststart", str(dst),
            ],
            check=True,
        )
        review_rows.append(
            {
                "review_index": index,
                "clip_id": source["clip_id"],
                "bv": source["bv"],
                "page": int(source["page"]),
                "source_group": source["source_group"],
                "split": source["split"],
                "parent_sha256": source["parent_sha256"],
                "parent_start_sec": float(source["start_sec"]),
                "parent_end_sec": float(source["end_sec"]),
                "parent_peak_sec": float(source["peak_sec"]),
                "proposal_score": float(source["proposal_score"]),
                "proposal_signals": json.loads(source["proposal_signals_json"]),
                "video": f"videos/{dst.name}",
                "video_sha256": sha256(dst),
                "materialization": "accurate_reencode_from_parent",
                "review_status": "TODO",
                "event_label": None,
                "release_in_clip": None,
                "release_time_in_clip_s": None,
                "ball_observability": None,
                "notes": "",
            }
        )
    return review_rows


def review_html(rows: list[dict]) -> str:
    data = json.dumps(rows, ensure_ascii=False)
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>P-EYE Batch29 event pilot review</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#eef2f7;color:#172033;font-family:system-ui,sans-serif}}
header{{display:flex;gap:18px;align-items:center;flex-wrap:wrap;padding:12px 18px;background:#15213d;color:white}}
header h1{{font-size:19px;margin:0}}main{{display:grid;grid-template-columns:minmax(620px,1fr) 390px;gap:14px;padding:14px}}
.stage{{background:#080d18;border-radius:9px;min-height:650px;display:flex;align-items:center;justify-content:center}}
video{{width:100%;max-height:82vh}}aside{{background:white;border-radius:9px;padding:14px;max-height:88vh;overflow:auto}}
button,.button{{font:inherit;padding:8px 10px;margin:3px;border:1px solid #94a3b8;border-radius:6px;background:white;cursor:pointer}}
.yes{{background:#087f5b;color:white;border-color:#087f5b}}.no{{background:#b42318;color:white;border-color:#b42318}}
.amb{{background:#b54708;color:white;border-color:#b54708}}.group{{padding:10px 0;border-top:1px solid #e2e8f0}}
.meta,.small{{font-size:13px;line-height:1.55}}.small{{color:#526075}}textarea{{width:100%;min-height:64px}}
input[type=range]{{width:100%}}@media(max-width:950px){{main{{grid-template-columns:1fr}}.stage{{min-height:430px}}}}
</style></head><body><header><h1>Batch29 · 投篮事件 pilot 审核</h1><strong id="progress"></strong><span id="title"></span></header>
<main><section class="stage"><video id="video" controls preload="metadata"></video></section><aside>
<div><button id="prev">← 上一条</button><button id="next">下一条 →</button></div>
<input id="slider" type="range" min="0" max="{len(rows)-1}" value="0"><div id="meta" class="meta"></div>
<div class="group"><b>1. 这 4 秒里是否有一次真实投篮出手？</b><br>
<button class="yes" id="shot">是投篮</button><button class="no" id="notshot">不是投篮</button><button class="amb" id="ambiguous">无法判断</button></div>
<div class="group"><b>2. 若是投篮，把视频停在球刚离手的位置</b><br>
<button class="yes" id="release">把当前时刻记为出手</button><button id="outside">有投篮，但出手不在片段内</button>
<div id="releaseValue" class="meta"></div></div>
<div class="group"><b>3. 球在关键阶段看得清吗？</b><br>
<button data-obs="CLEAR">清楚</button><button data-obs="PARTIAL">部分遮挡/模糊</button><button data-obs="TOO_HARD">肉眼也看不清</button></div>
<div class="group"><label>备注<textarea id="notes"></textarea></label></div>
<div class="group"><button id="clear">清除此条</button><button id="export">导出审核 JSON</button><label class="button">导入继续<input id="import" type="file" accept="application/json" hidden></label></div>
<p class="small">判定标准：真实投篮出手才点“是”；运球、上篮准备但未离手、传球、空动作均不是。出手时刻取篮球第一次与手分离的画面。标签只来自你的观察，自动分数不是真值。快捷键：S=投篮，N=非投篮，A=不确定，R=记录当前出手，←/→切换。</p>
</aside></main><script>
const INITIAL={data},KEY="p-eye-batch29-event-pilot-v1",EXPECTED={len(rows)};
let rows=JSON.parse(localStorage.getItem(KEY)||"null")||INITIAL,index=0;
const video=document.querySelector("#video"),slider=document.querySelector("#slider"),notes=document.querySelector("#notes"),cur=()=>rows[index];
function save(){{localStorage.setItem(KEY,JSON.stringify(rows))}}function done(){{return rows.filter(r=>r.review_status==="VERIFIED").length}}
function render(){{const r=cur();slider.value=index;video.src=r.video;notes.value=r.notes||"";document.querySelector("#progress").textContent="已审核 "+done()+" / "+rows.length;document.querySelector("#title").textContent=(index+1)+" · "+r.split+" · "+r.clip_id;document.querySelector("#meta").innerHTML="<b>来源</b> "+r.source_group+"<br><b>BV/P</b> "+r.bv+" / P"+r.page+"<br><b>原视频时段</b> "+r.parent_start_sec.toFixed(2)+"–"+r.parent_end_sec.toFixed(2)+" s<br><b>当前标签</b> "+(r.event_label||"待审核")+"<br><b>可观察性</b> "+(r.ball_observability||"未填");document.querySelector("#releaseValue").textContent=r.release_time_in_clip_s==null?(r.release_in_clip===false?"已标：出手不在片段内":"尚未标出手"):"已标出手：片段内 "+r.release_time_in_clip_s.toFixed(3)+" s"}}
function go(n){{index=Math.max(0,Math.min(rows.length-1,n));render()}}function verify(label){{const r=cur();r.event_label=label;r.review_status="VERIFIED";if(label!=="SHOT"){{r.release_in_clip=null;r.release_time_in_clip_s=null}}save();render()}}
document.querySelector("#prev").onclick=()=>go(index-1);document.querySelector("#next").onclick=()=>go(index+1);slider.oninput=e=>go(+e.target.value);
document.querySelector("#shot").onclick=()=>verify("SHOT");document.querySelector("#notshot").onclick=()=>verify("NOT_SHOT");document.querySelector("#ambiguous").onclick=()=>verify("AMBIGUOUS");
document.querySelector("#release").onclick=()=>{{const r=cur();r.event_label="SHOT";r.review_status="VERIFIED";r.release_in_clip=true;r.release_time_in_clip_s=+video.currentTime.toFixed(3);save();render()}};
document.querySelector("#outside").onclick=()=>{{const r=cur();r.event_label="SHOT";r.review_status="VERIFIED";r.release_in_clip=false;r.release_time_in_clip_s=null;save();render()}};
document.querySelectorAll("[data-obs]").forEach(b=>b.onclick=()=>{{cur().ball_observability=b.dataset.obs;save();render()}});notes.onchange=()=>{{cur().notes=notes.value;save()}};
document.querySelector("#clear").onclick=()=>{{Object.assign(cur(),{{review_status:"TODO",event_label:null,release_in_clip:null,release_time_in_clip_s:null,ball_observability:null,notes:""}});save();render()}};
document.querySelector("#export").onclick=()=>{{const missing=rows.filter(r=>r.review_status!=="VERIFIED").length;if(missing&&!confirm("还有 "+missing+" 条未审核，仍导出草稿？"))return;const blob=new Blob([JSON.stringify(rows,null,2)],{{type:"application/json"}}),a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=missing?"batch29_event_pilot_incomplete.json":"batch29_event_pilot_verified.json";a.click();URL.revokeObjectURL(a.href)}};
document.querySelector("#import").onchange=e=>{{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{{const x=JSON.parse(rd.result);if(!Array.isArray(x)||x.length!==EXPECTED)throw Error("应有 "+EXPECTED+" 条");rows=x;save();render()}};rd.readAsText(f)}};
document.onkeydown=e=>{{if(e.target.tagName==="TEXTAREA")return;if(e.key==="ArrowLeft")go(index-1);if(e.key==="ArrowRight")go(index+1);if(e.key.toLowerCase()==="s")verify("SHOT");if(e.key.toLowerCase()==="n")verify("NOT_SHOT");if(e.key.toLowerCase()==="a")verify("AMBIGUOUS");if(e.key.toLowerCase()==="r")document.querySelector("#release").click()}};render();
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ffmpeg", type=Path, default=DEFAULT_FFMPEG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    candidates = load_candidates(args.manifest)
    selected = select_source_balanced(candidates)
    counts = defaultdict(int)
    for row in selected:
        counts[(row["split"], row["source_group"])] += 1
    assert len(selected) == 70
    assert all(count == LIMITS[split] for (split, _), count in counts.items())
    assert not ({row["bv"] for row in selected} & BURNED_BV)
    assert {row["split"] for row in selected} == {"train", "development"}
    if args.self_test:
        print(json.dumps({"selected": len(selected), "groups": len(counts), "counts": dict(sorted((f"{k[0]}/{k[1]}", v) for k, v in counts.items()))}, indent=2))
        return

    args.output.mkdir(parents=True, exist_ok=False)
    if not args.ffmpeg.is_file():
        raise FileNotFoundError(args.ffmpeg)
    review_rows = materialize(selected, args.output, args.ffmpeg)
    frozen = {
        "schema_version": "P_EYE_BATCH29_EVENT_PILOT_V1",
        "status": "SELECTION_FROZEN_BEFORE_HUMAN_LABELS",
        "candidate_manifest": str(args.manifest),
        "candidate_manifest_sha256": sha256(args.manifest),
        "selection_rules": {
            "eligible_splits": list(LIMITS),
            "excluded_bv": sorted(BURNED_BV),
            "per_source_limits": LIMITS,
            "minimum_same_parent_peak_separation_s": MIN_PEAK_SEPARATION_S,
            "ranking": "proposal_score descending; deterministic parent-session round robin",
            "sealed_access": "FORBIDDEN_AND_NOT_ACCESSED",
        },
        "counts": {
            "total": len(review_rows),
            "train": sum(row["split"] == "train" for row in review_rows),
            "development": sum(row["split"] == "development" for row in review_rows),
            "source_groups": len({row["source_group"] for row in review_rows}),
        },
        "cases": review_rows,
    }
    (args.output / "PILOT_SELECTION_FROZEN.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "event_review.html").write_text(review_html(review_rows), encoding="utf-8")
    (args.output / "README_ZH.md").write_text(
        "# Batch29 投篮事件 pilot\n\n"
        "打开 `event_review.html`，逐条判断是否为真实投篮。若是，把视频停在球第一次离手的位置并记录出手；若出手不在 4 秒片段内，使用对应按钮。最后导出 JSON。\n\n"
        "本包共 70 条：52 train、18 development；16 个独立上传者来源。BV1854y1U7N1 与所有 sealed 数据均未进入。自动 proposal 只用于事先抽样，不是真值。\n",
        encoding="utf-8",
    )
    print(json.dumps(frozen["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
