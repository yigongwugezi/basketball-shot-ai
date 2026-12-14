const fs = require("node:fs");
const path = require("node:path");
const ui = require("../shot-analyzer-prototype/ui-model.js");

if (process.argv.length < 3) throw new Error("usage: node scripts/evaluate_coordination_v2.js REPORT.json [...]");

for (const file of process.argv.slice(2)) {
  const report = JSON.parse(fs.readFileSync(file, "utf8"));
  if ((report.p_eye?.execution_status || report.p_eye?.status) === "ERROR_FALLBACK_TO_LEGACY_EYE") {
    process.stdout.write(`${JSON.stringify({ case: path.basename(file), status: "EYE_ERROR", coordination_v2: null })}\n`);
    continue;
  }
  const frames = report.dense_ball_observations?.frames || [];
  const action = report.action_sequence;
  const identityConfirmed = ui.ballIdentityStatus(report.p_eye) === "CONFIRMED";
  const qualified = {
    ...action,
    ball_loading_sequence: identityConfirmed
      ? ui.detectBallLoadingSequence(action, frames) || action.ball_loading_sequence
      : action.ball_loading_sequence,
    moving_collection_start_frame: identityConfirmed ? ui.detectMovingShotCollectionStart(action, frames) : null,
    pose_view_context: ui.detectPoseViewContext(action, frames),
  };
  const legacy = ui.coachPlan(qualified);
  const v2 = ui.coordinationV2Plan(qualified, identityConfirmed);
  process.stdout.write(`${JSON.stringify({
    case: path.basename(file).match(/_(\d{3})_/)?.[1] || path.basename(file),
    view: qualified.pose_view_context?.status,
    legacy: legacy.primary?.code || null,
    coordination_v2: v2.primary?.code || null,
    focus: v2.primary?.focusCode || v2.primary?.code || null,
    identity_confirmed: identityConfirmed,
    status: v2.status,
    title: v2.primary?.title || v2.headline,
  })}\n`);
}
