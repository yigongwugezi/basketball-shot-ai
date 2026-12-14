(function exposeModel(root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.PShotModel = api;
})(typeof globalThis !== "undefined" ? globalThis : window, function createModel() {
  function snapshotAt(snapshots, index) {
    if (!Array.isArray(snapshots) || snapshots.length === 0) return null;
    const safeIndex = Math.max(0, Math.min(snapshots.length - 1, Number(index) || 0));
    return snapshots[safeIndex];
  }

  function filterRecords(records, distance = "全部", query = "") {
    const needle = query.trim().toLocaleLowerCase("zh-CN");
    return records.filter((record) => {
      const matchesDistance = distance === "全部" || record.distance === distance;
      const haystack = `${record.date} ${record.distance} ${record.title} ${record.detail}`.toLocaleLowerCase("zh-CN");
      return matchesDistance && (!needle || haystack.includes(needle));
    });
  }

  function validateMock(data) {
    const report = data?.report;
    if (!report || report.status !== "AVAILABLE_SINGLE") return false;
    const required = ["title", "observation", "possibleEffect", "cue"];
    return required.every((key) => typeof report[key] === "string" && report[key].length > 0)
      && Array.isArray(report.evidenceFrames) && report.evidenceFrames.length > 0
      && Array.isArray(data.snapshots) && data.snapshots.length === report.evidenceFrames.length
      && Array.isArray(report.actionTimeline) && report.actionTimeline.length >= 5
      && Array.isArray(report.keyframes) && report.keyframes.length >= 4
      && Array.isArray(report.quality) && report.quality.length > 0
      && Boolean(report.flight?.status);
  }

  // Presentation consumes the existing coach plan; it does not derive diagnoses from measurements.
  function presentPlan(plan, failure = false) {
    const labels = {
      PILOT_FINDING: ["初步观察", "下一球", "finding"],
      SINGLE_OBSERVATION: ["这球看清的动作", "下一球怎么比较", "neutral"],
      NO_SUPPORTED_ISSUE: ["本球暂无调整建议", "下一球", "positive"],
      PARTIAL_EVIDENCE: ["有些动作没看清", "下次怎么拍", "limited"],
      POSE_ONLY: ["只能看身体动作", "下一步", "limited"],
      CONTEXT_ONLY: ["这个角度影响判断", "下次怎么拍", "limited"],
      WITHHELD: ["这次还看不清", "重新拍摄", "limited"],
      ERROR: ["分析未完成", "稍后重试", "error"]
    };
    const status = failure ? "ERROR" : Object.hasOwn(labels, plan?.status) ? plan.status : "WITHHELD";
    const [label, nextLabel, tone] = labels[status];
    const known = failure || Object.hasOwn(labels, plan?.status);
    const primary = plan?.primary || plan?.reviews?.[0];
    return {
      status, label: status === "CONTEXT_ONLY" ? ({ timing_context: "视频含定格或重复画面", moving_shot_context: "先看收球和移动的过程" }[primary?.code] || label) : label, nextLabel, tone,
      title: known && plan?.headline || "这次还没看清动作",
      observation: known && primary?.detail || "关键动作还没看清。",
      explanation: known && plan?.impact || "先补全画面，再看要不要调整。",
      cue: known && plan?.drill || "请完整拍摄一次投篮后重试。",
      isFinding: status === "PILOT_FINDING" && plan?.available === true,
      canRetry: status === "ERROR"
    };
  }

  return { snapshotAt, filterRecords, validateMock, presentPlan };
});
