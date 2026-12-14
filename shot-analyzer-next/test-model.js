const assert = require("node:assert/strict");
require("./mock-data.js");
const model = require("./model.js");

assert.equal(model.validateMock(global.PShotMock), true);
assert.equal(model.snapshotAt(global.PShotMock.snapshots, -4).frame, 18);
assert.equal(model.snapshotAt(global.PShotMock.snapshots, 99).frame, 31);
assert.equal(model.filterRecords(global.PShotMock.records, "中距离").length, 3);
assert.equal(model.filterRecords(global.PShotMock.records, "全部", "证据不足").length, 1);
assert.equal(model.filterRecords(global.PShotMock.records, "三分", "不存在").length, 0);
assert.equal(global.PShotMock.report.actionTimeline.find((item) => item.phase === "确认离手").frame, 38);
assert.equal(global.PShotMock.report.flight.observed, 9);
assert.equal(global.PShotMock.report.quality.filter((item) => item.state === "pass").length, 3);

console.log("shot-analyzer-next model checks passed");

for (const [key, scenario] of Object.entries(global.PShotMock.scenarios)) {
  const result = model.presentPlan(scenario.plan, scenario.failure);
  assert.ok(result.title && result.observation && result.cue, key);
  assert.equal(result.isFinding, key === "finding", key);
  assert.equal(result.canRetry, key === "error", key);
}
assert.equal(model.presentPlan({ status: "FUTURE_STATUS", headline: "do not expose" }).title, "这次还没看清动作");
assert.equal(model.presentPlan(null).status, "WITHHELD");
assert.equal(model.presentPlan({ status: "NO_SUPPORTED_ISSUE" }).label, "本球暂无调整建议");
assert.doesNotMatch(model.presentPlan({ status: "NO_SUPPORTED_ISSUE", primary: { code: "coach_no_supported_issue" } }).label, /衔接连贯/);
const localObservation=model.presentPlan({status:"SINGLE_OBSERVATION",available:true,headline:"下蹲时，上身比准备时更斜"});
assert.equal(localObservation.label,"这球看清的动作");
assert.equal(localObservation.tone,"neutral");
assert.equal(localObservation.isFinding,false);
assert.equal(model.presentPlan(global.PShotMock.scenarios.retake.plan).cue.includes("手机移近"), true);
assert.equal(model.presentPlan(global.PShotMock.scenarios.error.plan, true).nextLabel, "稍后重试");
assert.equal(model.presentPlan({ status: "CONTEXT_ONLY", primary: { code: "timing_context" } }).label, "视频含定格或重复画面");
assert.equal(model.presentPlan({ status: "CONTEXT_ONLY", primary: { code: "moving_shot_context" } }).label, "先看收球和移动的过程");
assert.equal(model.presentPlan({ status: "CONTEXT_ONLY", primary: { code: "rear_view_context" } }).label, "这个角度影响判断");
