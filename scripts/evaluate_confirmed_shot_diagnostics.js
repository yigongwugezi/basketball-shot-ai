const fs = require("fs");
const path = require("path");
const ui = require("../shot-analyzer-prototype/ui-model.js");

const root = path.resolve(__dirname, "..");
const manifest = JSON.parse(fs.readFileSync(path.join(root, "artifacts", "confirmed_video_ground_truth_20260923.json"), "utf8"));
const artifactBySequence = {
  7: "api_user007_current_20260923.json",
  8: "api_user008_current_20260923.json",
  10: "api_confirmed_010_20260923.json",
  11: "api_user011_current_20260923.json",
  12: "api_confirmed_012_20260923.json",
  19: "api_confirmed_019_20260923.json",
  20: "api_confirmed_020_20260923.json",
  21: "api_confirmed_021_20260923.json",
  22: "api_confirmed_022_20260923.json",
  37: "api_confirmed_037_20260924.json",
};

const rows = [];
for (const video of manifest.videos.filter((item) => item.action_event_validation_eligible)) {
  const artifact = artifactBySequence[video.sequence];
  const report = JSON.parse(fs.readFileSync(path.join(root, "artifacts", artifact), "utf8"));
  const action = report.action_sequence || {};
  const identityConfirmed = ui.ballIdentityStatus(report.p_eye) === "CONFIRMED";
  const derivedBallLoading = identityConfirmed ? ui.detectBallLoadingSequence(action, report.dense_ball_observations?.frames) : null;
  const movingCollectionStart = identityConfirmed ? ui.detectMovingShotCollectionStart(action, report.dense_ball_observations?.frames) : null;
  const poseViewContext = ui.detectPoseViewContext(action, report.dense_ball_observations?.frames);
  const actionForPlan = {
    ...action,
    ball_loading_sequence: derivedBallLoading || action.ball_loading_sequence,
    moving_collection_start_frame: movingCollectionStart,
    pose_view_context: poseViewContext,
  };
  const plan = ui.coachPlan(actionForPlan);
  const reviews = (plan.reviews || []).map((item) => ({
    code: item.code || "maintain",
    rule_id: item.rule?.id || item.ruleId || null,
    rule_status: item.rule?.status || null,
    title: item.title,
    start_frame: item.startFrame ?? item.frameIndex ?? null,
    end_frame: item.endFrame ?? item.frameIndex ?? null,
  }));
  rows.push({
    sequence: video.sequence,
    file: video.file,
    api_artifact: artifact,
    action_status: action.status,
    release_event_status: action.release_event_status,
    release_frame: action.release_frame,
    p_eye_qualification: report.p_eye?.qualification?.status || report.p_eye?.qualification || null,
    expected_context: video.moving_context_validation_eligible ? "moving" : video.view_context_validation_eligible ? "rear" : "stationary",
    plan_available: plan.available,
    headline: plan.headline,
    primary_code: plan.primary?.code || null,
    reviews,
  });
}

const invalid = rows.filter((row) => row.action_status !== "AVAILABLE" || !row.plan_available);
const contextErrors = rows.filter((row) => row.expected_context === "moving" && row.primary_code !== "moving_shot_context");
const expectationErrors = rows.filter((row) => {
  const expected = manifest.videos.find((video) => video.sequence === row.sequence)?.diagnostic_expectation;
  const primary = row.reviews[0];
  return !expected || row.primary_code !== expected.primary_code
    || primary?.start_frame !== expected.start_frame || primary?.end_frame !== expected.end_frame;
});
const payload = {
  version: "2026-09-23.1",
  scope: "Human-confirmed shots with manually checked action evidence only.",
  limitation: "This is a pipeline and output audit. It is not a diagnostic accuracy score until each issue has independent human labels.",
  summary: {
    eligible_shots: rows.length,
    action_available: rows.filter((row) => row.action_status === "AVAILABLE").length,
    plan_available: rows.filter((row) => row.plan_available).length,
    invalid_count: invalid.length,
    moving_context_cases: rows.filter((row) => row.expected_context === "moving").length,
    moving_context_correct: rows.filter((row) => row.expected_context === "moving" && row.primary_code === "moving_shot_context").length,
    rear_context_cases: rows.filter((row) => row.expected_context === "rear").length,
    rear_context_correct: rows.filter((row) => row.expected_context === "rear" && row.primary_code === "rear_view_context").length,
    context_error_count: contextErrors.length,
    expectation_error_count: expectationErrors.length,
    primary_counts: rows.reduce((counts, row) => {
      const key = row.primary_code || "none";
      counts[key] = (counts[key] || 0) + 1;
      return counts;
    }, {}),
  },
  videos: rows,
};

const output = path.join(root, "artifacts", "confirmed_shot_diagnostic_validation_20260923.json");
fs.writeFileSync(output, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
console.log(JSON.stringify(payload.summary, null, 2));
for (const row of rows) console.log(`${String(row.sequence).padStart(3, "0")} f${row.release_frame}: ${row.headline} [${row.reviews.map((item) => item.code).join(", ")}]`);
if (expectationErrors.length) {
  for (const row of expectationErrors) console.error(`EXPECTATION_MISMATCH ${row.sequence}: ${row.primary_code} ${row.reviews[0]?.start_frame}-${row.reviews[0]?.end_frame}`);
}
if (invalid.length || contextErrors.length || expectationErrors.length) process.exitCode = 1;
