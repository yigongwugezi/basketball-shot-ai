const assert = require("node:assert/strict");
const catalog = require("../shot-analyzer-prototype/diagnostic-catalog.js");
const ui = require("../shot-analyzer-prototype/ui-model.js");
const loadedFrameUrls = [];
const previousImage = global.Image;
global.Image = class { set src(value) { loadedFrameUrls.push(value); } };
try {
  const prefetch = ui.prefetchEvidenceFrames(Array.from({ length: 100 }, (_, index) => ({ image_data_url: `frame-${index}` })), 0);
  prefetch(0); prefetch(0); prefetch(1);
  assert.deepEqual(loadedFrameUrls, ["frame-1", "frame-2", "frame-3", "frame-4", "frame-5"]);
  prefetch(90);
  assert.deepEqual(loadedFrameUrls.slice(5), ["frame-91", "frame-92", "frame-93", "frame-94"]);
} finally {
  if (previousImage === undefined) delete global.Image; else global.Image = previousImage;
}

assert.match(ui.poseFrameNote(null), /没看清身体动作/);
assert.match(ui.poseFrameNote({ pose: {} }), /实线.*关节位置/);
assert.match(ui.poseFrameNote({ pose: { pose_observation_type: "OBSERVED_MODEL_POSE" } }), /实线/);
assert.match(ui.poseFrameNote({ pose: { pose_observation_type: "ESTIMATED_SHORT_GAP" } }), /虚线.*前后画面补出.*偏差/);
assert.equal(ui.actionPhaseLabel({ key: "loading", label: "下沉蓄力" }), "下蹲");
assert.equal(ui.actionPhaseLabel({ key: "upward_drive", label: "上升发力" }), "起身");
assert.equal(ui.actionPhaseLabel({ key: "release", label: "球离手" }), "球离手");
assert.equal(ui.actionPhaseLabel(null), "动作回看");

assert.equal(new Set(catalog.rules.map((rule) => rule.id)).size, catalog.rules.length);
assert.equal(catalog.rules.length, 36);
assert.deepEqual(new Set(catalog.rules.map((rule) => rule.status)), new Set(Object.values(catalog.statuses)));
assert.equal(catalog.ruleById("CHAIN-01").status, "AVAILABLE_SINGLE");
assert.equal(catalog.ruleById("CHAIN-04").status, "AVAILABLE_SESSION");
assert.equal(catalog.ruleById("BAL-02").status, "AVAILABLE_SESSION");
assert.equal(catalog.ruleById("CONS-01").status, "AVAILABLE_SESSION");
assert.equal(catalog.ruleById("BALL-01").status, "CONDITIONAL_BALL");
assert.equal(catalog.ruleById("PATH-02").status, "PILOT_SINGLE");
for (const id of ["CHAIN-05", "TEMPO-01", "REL-03"]) {
  assert.equal(catalog.ruleById(id).status, "PILOT_SINGLE");
}
assert.equal(catalog.ruleById("BAL-04").status, "PILOT_SINGLE");
for (const rule of catalog.rules.filter(rule => ["AVAILABLE_SINGLE", "PILOT_SINGLE"].includes(rule.status))) {
  assert.ok(rule.sources.length >= 1, `Missing reference for ${rule.id}`);
  assert.ok(rule.sources.every(source => source.url.startsWith("https://") && source.scope && source.kind));
  assert.ok(rule.sources.every(source => source.finding && source.relevance && source.locator && source.role && source.citation));
  assert.match(rule.sources[0].kind, /论文/, `A manual must not lead the evidence for ${rule.id}`);
  assert.ok(rule.evidenceNote, `Missing claim-specific interpretation for ${rule.id}`);
}
const updatedReferences = ui.playerReport({ primary: { code: "coordination_early_hand_set", rule: { id: "CHAIN-03", sources: [{ title: "过时手册" }] } } });
assert.equal(updatedReferences.references[0].id, "A08", "Saved reports must resolve the current references without changing observations");
assert.match(updatedReferences.evidenceNote, /球是自然下沉/);
assert.match(ui.referenceSummary({ primary: { code: "high_hand_preparation" } }), /具体发现：[\s\S]*原文位置：[\s\S]*https:\/\//);
assert.match(ui.playerReport({ primary: { code: "pose_only_observation" } }).evidenceNote, /罚球离手.*下蹲姿态.*依据还不充分/);
assert.ok(ui.playerReport({ primary: { code: "coach_no_supported_issue" } }).references.length);
assert.equal(ui.referenceSummary({ primary: { code: "coach_withheld" } }), "");
assert.equal(catalog.sources.drift.kind, "研究论文", "N01 now has a methods/results/discussion full-text check");
assert.equal(catalog.ruleById("PATH-02").sources[0].id, "N95");
assert.ok(catalog.ruleById("PATH-02").sources.some(source => source.id === "N16"));
assert.match(catalog.sources.backwardPreparation.finding, /熟练组.*向后上方/);
assert.match(catalog.sources.backwardPreparation.scope, /没有试验减少绕头.*头后.*球与头部的位置/);
assert.match(catalog.ruleById("PATH-02").evidenceNote, /熟练投手.*向后上举/);
assert.match(ui.referenceSummary({ primary: { code: "ball_behind_head", rule: { id: "PATH-02", sources: [] } } }), /Tanabe[\s\S]*10\.5432\/jjpehss\.16058/);
assert.match(catalog.sources.ballPath.scope, /仅有期刊摘要.*方法全文尚未取得/);
assert.match(catalog.sources.practiceDesign.scope, /缺少随机对照/);
assert.match(catalog.ruleById("PATH-02").evidenceNote, /教练案例/);
assert.equal(catalog.ruleById("CHAIN-03").sources.at(-1).id, "N21");
assert.match(catalog.sources.trainingTempo.finding, /40%.*30%/);
assert.match(catalog.sources.trainingTempo.relevance, /完成动作的用时.*球速.*另外测量/);
assert.match(catalog.sources.trainingTempo.scope, /没有对照组或隔日测试/);
assert.match(catalog.sources.dip.citation, /2018.*2021.*同一研究/);
assert.match(catalog.sources.dip.finding, /出手用时较长.*高中组第二距离.*都是51.1%/);
assert.match(catalog.sources.dip.scope, /同一批36人.*合计一项研究.*质量评分.*实际命中率.*动作用时.*球速应分别看/);
assert.match(ui.referenceSummary({ primary: { rule: { id: "CHAIN-03" } } }), /都是51.1%[\s\S]*附录E[\s\S]*63116c17/);
assert.ok(catalog.ruleById("REL-02").sources.some(source => source.id === "N22"));
assert.match(catalog.sources.followThroughMechanism.scope, /虚拟球.*没有单独比较篮球随挥时长/);
assert.match(ui.referenceSummary({ primary: { code: "follow_through", rule: { id: "REL-02" } } }), /跨任务研究论文/);
assert.doesNotMatch(catalog.sources.releaseCoordination.finding, /0\.01|10ms|16ms/);
assert.match(catalog.sources.releaseCoordination.scope, /摘要不同版本.*不一致.*短于30fps/);
for (const id of ["REL-02", "REL-03"]) {
  const summary = ui.referenceSummary({ primary: { rule: { id } } });
  assert.match(summary, /不能据此给本视频的肘腕配合判错/);
  assert.doesNotMatch(summary, /最后0\.01秒/);
}
for (const code of ["coordination_continuous", "coach_no_supported_issue"]) {
  const report = ui.playerReport({ primary: { code } });
  assert.ok(report.references.some(source => source.id === "N28"));
  assert.match(report.evidenceNote, /隔天/);
  assert.match(ui.referenceSummary({ primary: { code } }), /设备遮挡视听.*减少报告或口令的效果另需验证/s);
}
assert.match(catalog.sources.retention.scope, /不建议照搬遮挡训练/);
assert.equal(Object.keys(catalog.sources).length, 40);
for (const key of ["distanceCoordination", "ballPreparation", "basketballFollowThrough", "relativeTiming", "individualCues"]) {
  const source = catalog.sources[key];
  assert.equal(source.kind, "研究论文");
  for (const field of ["id", "title", "role", "citation", "finding", "relevance", "scope", "locator"]) assert.ok(source[field], `${key}.${field}`);
  assert.equal(new URL(source.url).protocol, "https:");
}
assert.match(catalog.sources.distanceCoordination.scope, /碰框.*仅4人.*平均速度.*力量.*能量.*另行测量/);
assert.match(catalog.sources.ballPreparation.citation, /未标明年份/);
assert.match(catalog.sources.ballPreparation.scope, /膝最弯.*离手位置需单独记录.*碰框.*实际命中率.*尚未检验/);
assert.match(catalog.sources.basketballFollowThrough.finding, /差异不显著.*0.35/);
assert.match(catalog.sources.basketballFollowThrough.scope, /不足以确认.*相同/);
assert.match(catalog.sources.relativeTiming.scope, /落点评分.*实际命中率需单独记录.*故意放慢.*尚未验证/);
assert.match(catalog.sources.individualCues.scope, /未随机.*没有后续效果验证/);
assert.ok(catalog.ruleById("CHAIN-03").sources.some(source => source.id === "N145"));
assert.ok(catalog.ruleById("TEMPO-01").sources.some(source => source.id === "N165"));
assert.ok(catalog.preparationSources.some(source => source.id === "N161"));
assert.ok(catalog.normalSources.some(source => source.id === "N179"));
for (const id of ["REL-02", "REL-03"]) assert.equal(catalog.ruleById(id).sources[0].id, "N146");
const timingTrialPlan = { available: true, status: "PILOT_FINDING", primary: { code: "coordination_pause", rule: { id: "TEMPO-01", practice: "过时改法" } } };
const timingTrial = ui.playerReport(timingTrialPlan);
assert.equal(timingTrial.practice, catalog.ruleById("TEMPO-01").practice, "Saved plans use the current trial text, not stale embedded guidance");
assert.match(timingTrial.practice, /同一距离.*交替.*之后不加提示/);
assert.match(ui.referenceSummary(timingTrialPlan), /下一组怎么比较[\s\S]*这条判断和建议的依据/);
for (const status of ["WITHHELD", "ERROR", "PARTIAL_EVIDENCE", "CONTEXT_ONLY"]) {
  assert.equal(ui.playerReport({ ...timingTrialPlan, status }).practice, null, `No correction trial for ${status}`);
}
assert.equal(ui.playerReport({ ...timingTrialPlan, available: false }).practice, null);
assert.equal(ui.playerReport({ primary: timingTrialPlan.primary }).practice, null, "Missing qualification must not enable a trial");
const poseTrial = ui.playerReport({ ...timingTrialPlan, status: "POSE_ONLY", primary: { code: "pose_only_observation", rule: { id: "TEMPO-01" } } });
assert.equal(poseTrial.practice, catalog.posePractice, "Pose-only observations must not inherit confirmed-release timing advice");
assert.match(poseTrial.practice, /下沉和起身|下沉与起身/);
assert.equal(ui.playerReport({ status: "POSE_ONLY", primary: { code: "high_hand_preparation" } }).practice, catalog.preparationPractice);
assert.equal(ui.playerReport({ status: "NO_SUPPORTED_ISSUE", primary: { code: "coach_no_supported_issue" } }).practice, catalog.normalPractice);
assert.match(ui.playerReport({ status: "SINGLE_OBSERVATION", primary: { ruleId: "REL-02" } }).practice, /比较手感与实际进球.*避免刻意锁肘/);
for (const source of Object.values(catalog.sources)) {
  for (const field of ["id", "title", "role", "citation", "finding", "relevance", "scope", "locator"]) assert.ok(source[field], `${source.id}.${field}`);
}
assert.ok(timingTrial.references.some(source => source.id === "N123"), "The cue comparison needs its own evidence, not just a mechanism paper");
assert.ok(timingTrial.references.some(source => source.id === "N141"), "Withdrawal testing needs evidence across all supported correction reports");
assert.equal(new Set(timingTrial.references.map(source => source.id)).size, timingTrial.references.length);
assert.match(catalog.sources.cueComparison.scope, /尚未核实.*是否适合你.*试投比较/);
assert.match(catalog.sources.feedbackFrequency.scope, /不规定人人66%.*不当两次独立验证/);
assert.match(catalog.sources.postureIntervention.finding, /实际命中.*没有显著改善/);
assert.match(catalog.sources.languageCues.scope, /向圈方向变化未显著/);
assert.match(catalog.sources.ballArcExperiment.scope, /原图也尚未核实.*个人适合的出手角度.*本系统测角.*另行验证/);
assert.ok(catalog.ruleById("BALL-02").sources.length);
assert.equal(catalog.ruleById("BALL-02").status, "CONDITIONAL_BALL");
assert.ok(catalog.ruleById("HAND-01").sources.some(source => source.id === "N115"));
assert.equal(catalog.ruleById("HAND-01").status, "WITHHELD_SENSOR", "A positive intervention must not unlock unmeasured guide-hand force");
const preparationTrial = ui.playerReport({ status: "POSE_ONLY", primary: { code: "high_hand_preparation" } });
assert.ok(preparationTrial.references.some(source => source.id === "N80"));
assert.ok(preparationTrial.references.some(source => source.id === "N88"));
assert.ok(!preparationTrial.references.some(source => source.id === "N123"), "Pose-only follow-up is not a corrective cue prescription");
assert.ok(!ui.playerReport({ ...timingTrialPlan, status: "WITHHELD" }).references.some(source => source.id === "N141"));
assert.ok(ui.playerReport({ status: "PILOT_FINDING", primary: { code: "ball_behind_head", ruleId: "PATH-02" } }).references.some(source => source.id === "N121"));
assert.equal(catalog.ruleById("PATH-03").status, "AVAILABLE_SESSION");
assert.equal(ui.diagnosticMaturity(catalog.ruleById("CHAIN-03")).label, "初步判断");
assert.equal(ui.diagnosticMaturity(catalog.ruleById("CHAIN-01")).label, "单球观察");
assert.match(ui.diagnosticMaturity(catalog.ruleById("CHAIN-03")).note, /看对应画面/);
assert.equal(ui.diagnosticMaturity(null).label, "本次观察");
assert.equal(catalog.ruleById("HAND-01").status, "WITHHELD_SENSOR");

const qualified = {
  release_time: 1.73,
  trusted_flight: { temporal_span_ms: 420, point_count: 14 },
  release_state: {
    qualification: "HIGH",
    release_time: 1.73,
    speed_mps: 7.9,
    elevation_angle_deg: 51.2,
  },
};
const high = ui.analysisSummary(qualified, null);
assert.equal(high.qualified, true);
assert.equal(high.level, "HIGH");
assert.equal(high.speed, 7.9);
assert.equal(high.angle, 51.2);
assert.equal(high.observations, 14);
const gated = ui.analysisSummary(qualified, null, { flight_trajectory_ready: false, reason: "观测不足" });
assert.equal(gated.qualified, false);
assert.equal(gated.trajectoryReady, false);
assert.equal(gated.speed, null);
assert.equal(gated.failure.title, "没有拍清球路，但仍可分析身体动作");
assert.equal(ui.analysisSummary(qualified, null, {
  flight_trajectory_ready: false, shot_motion: { direct_frame_count: 3, verified_tracking_frame_count: 2 },
}).trajectoryReady, true);
assert.equal(ui.analysisSummary(qualified, null, {
  flight_trajectory_ready: false, shot_motion: { direct_frame_count: 3 },
}).failure.title, "可以回看球路，但不能准确计算球速和角度");
assert.equal(ui.analysisSummary(qualified, null, {
  flight_trajectory_ready: false,
  shot_motion: { direct_frame_count: 0 },
  post_release_observed: { direct_frame_count: 9, displayable: true },
}).trajectoryReady, true);

const fitted = ui.fitFlightCurve(Array.from({ length: 12 }, (_, frame_index) => ({
  frame_index,
  center_x_px: 100 + 9 * frame_index,
  center_y_px: 200 - 13 * frame_index + frame_index ** 2,
  bbox: [0, 0, 24, 24],
  selected_ball_observation: { source: "release_ball_yolo" },
})), { flight_trajectory_ready: true, free_flight: { start_frame: 0, end_frame: 11 } });
assert.ok(fitted);
assert.ok(fitted.rms < 0.001);
const sparseFrames = [0, 3, 6, 9].map((frame_index) => ({
  frame_index, center_x_px: 100 + 9 * frame_index,
  center_y_px: 200 - 13 * frame_index + frame_index ** 2,
  bbox: [0, 0, 24, 24], selected_ball_observation: { source: "release_ball_yolo" },
}));
const sparseFit = ui.fitFlightCurve(sparseFrames, {
  flight_trajectory_ready: false,
  free_flight: { frame_count: 10, start_frame: 0, end_frame: 9 },
});
assert.ok(sparseFit);
assert.equal(sparseFit.qualified, false);
assert.equal(sparseFit.coverage, 0.4);
assert.ok(ui.fitFlightCurve(sparseFrames.map((frame) => ({ ...frame, frame_index: frame.frame_index + 4 })),
  { flight_trajectory_ready: false, free_flight: { frame_count: 0 } }, 3));
assert.equal(ui.fitFlightCurve([], { flight_trajectory_ready: false }), null);

const unqualified = {
  release_state: {
    qualification: "UNQUALIFIED",
    speed_mps: 99,
    elevation_angle_deg: 99,
    reason: "insufficient temporal support",
  },
};
const hidden = ui.analysisSummary(unqualified, { detection_frame_count: 3 });
assert.equal(hidden.qualified, false);
assert.equal(hidden.speed, null);
assert.equal(hidden.angle, null);
assert.equal(hidden.failure.title, "没有连续看清篮球路线");

const calibratedMissing = ui.analysisSummary({
  trusted_flight: { point_count: 16, temporal_span_ms: 500 },
  release_state: { qualification: "UNQUALIFIED", reason: "metric profile solutions are unstable" },
}, { detection_frame_count: 16 });
assert.equal(calibratedMissing.trajectoryReady, true);
assert.equal(calibratedMissing.failure.title, "暂时不能准确计算球速和出手角度");

const coach = ui.coachingSummary({
  status: "AVAILABLE",
  deepest_knee_bend: { relative_to_release_ms: -267 },
  loading_to_release_motion: { knee_extension_deg: 34.6 },
  peak_knee_extension: { relative_to_release_ms: -100 },
  peak_elbow_extension: { relative_to_release_ms: -133 },
  knee_to_elbow_peak_ms: -33,
  pelvis_apex: { relative_to_release_ms: 67 },
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 1 },
});
assert.equal(coach.available, true);
assert.match(coach.headline, /没有发现/);
assert.match(coach.observation, /33 ms/);

const checklist = ui.coachingChecklist({
  status: "AVAILABLE",
  deepest_knee_bend: { angle_deg: 137.2, relative_to_release_ms: -267 },
  loading_to_release_motion: { knee_extension_deg: 34.6, elbow_extension_deg: 52.1 },
  peak_knee_extension: { relative_to_release_ms: -100 },
  peak_elbow_extension: { relative_to_release_ms: -133 },
  knee_to_elbow_peak_ms: -33,
  release_height_body_heights: 1.419,
  hand_ball_distance_body_heights_at_release: 0.247,
  pelvis_apex: { relative_to_release_ms: 67 },
  loading_to_release_pelvis_sway_body_heights: 0.014,
  loading_to_release_torso_lean_change_deg: -2.1,
  follow_through_arm_evidence: { window_ms: [100, 300], wrist_above_shoulder_fraction: 1, median_elbow_angle_deg: 166.8 },
}, { trusted_flight: { start_frame: 45, end_frame: 60, point_count: 16 }, release_state: { qualification: "UNQUALIFIED" } });
assert.equal(checklist.length, 7);
assert.match(checklist[6].interpretation, /篮球路线可以回看/);
const intervalAction = {
  status: "AVAILABLE", release_event_status: "CONFIRMED_P_EYE_INTERVAL", release_frame: 118,
  deepest_knee_bend: { angle_deg: 140, relative_to_release_ms: null, relative_to_release_ms_range: [-1120, -1000] },
  peak_knee_extension: { relative_to_release_ms: null, relative_to_release_ms_range: [-1000, -880] },
  peak_elbow_extension: { relative_to_release_ms: null, relative_to_release_ms_range: [-120, 0] },
  pelvis_apex: { relative_to_release_ms: null, relative_to_release_ms_range: [0, 120] },
  knee_to_elbow_peak_ms: 880,
  follow_through_arm_evidence: { window_ms: [120, 480], wrist_above_shoulder_fraction: 1, median_elbow_angle_deg: 160 },
};
assert.match(ui.coachingSummary(intervalAction).observation, /-1120～-1000 ms/);
assert.doesNotMatch(ui.coachingSummary(intervalAction).observation, /null ms|离手 0 ms/);
const intervalChecklist = ui.coachingChecklist(intervalAction);
assert.match(intervalChecklist[0].observation, /-1120～-1000 ms/);
assert.match(intervalChecklist[3].observation, /0～120 ms/);
assert.doesNotMatch(intervalChecklist.map((item) => item.observation).join(" "), /null ms|— 倍/);

const plan = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 44,
  peak_elbow_extension: { frame_index: 40 },
  knee_to_elbow_peak_ms: -33,
  pelvis_apex: { frame_index: 46, relative_to_release_ms: 67 },
  loading_to_release_pelvis_sway_body_heights: 0.014,
  loading_to_release_torso_lean_change_deg: -2.1,
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 1 },
});
assert.match(plan.headline, /动作衔接比较连贯/);
assert.ok(plan.strengths.length >= 2);
assert.equal(plan.reviews.length, 1);
assert.equal(plan.primary.code, "maintain");
assert.match(plan.impact, /保持现在的动作/);
assert.match(plan.drill, /下一球/);
const screenMotion = ui.coachPlan({ status: "AVAILABLE", release_frame: 46,
  loading_to_release_pelvis_sway_body_heights: 0.209 });
assert.equal(screenMotion.primary.code, "screen_horizontal_motion");
assert.equal(screenMotion.primary.rule, null);
assert.match(screenMotion.primary.detail, /不能判断左右漂移或动作错误/);
assert.match(screenMotion.drill, /不用刻意消除/);
assert.doesNotMatch(plan.drill, /5 次|记录|一组/);

const stableLandingPlan = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 44,
  landing_observation: {
    status: "AVAILABLE",
    classification: "STABLE_IN_VISIBLE_WINDOW",
    landing_frame: 50,
    stable_window_end_frame: 56,
    post_contact_lateral_range_body_heights: 0.021,
  },
});
assert.ok(stableLandingPlan.strengths.some((item) => item.title.includes("落地")));
assert.match(stableLandingPlan.strengths.find(item => item.code === "landing_stable").detail, /不判断真实落地稳定性/);
const fixedCameraLanding = ui.coachPlan({status:"AVAILABLE",release_frame:44,camera_motion:{status:"STABLE"},
  landing_observation:{status:"AVAILABLE",classification:"STABLE_IN_VISIBLE_WINDOW",landing_frame:50,
    stable_window_end_frame:56,post_contact_lateral_range_body_heights:.021}});
assert.equal(fixedCameraLanding.strengths.find(item => item.code === "landing_stable").title,"落地后的短时间比较稳定");

const fallbackPlan = ui.coachPlan({
  status: "AVAILABLE", release_frame: 56,
  release_event_status: "UNVERIFIED_FALLBACK",
  reason: "关键帧按视频比例估计；离手时刻未核实。",
});
assert.equal(fallbackPlan.available, false);
assert.match(fallbackPlan.headline, /没能确认球何时离手/);
assert.match(fallbackPlan.impact, /错误建议/);

const noConfirmedShot = ui.coachPlan({ status: "WITHHELD", reason: "缺少可靠出手帧" });
assert.equal(noConfirmedShot.available, false);
assert.match(noConfirmedShot.headline, /没有找到可确认的完整投篮/);
assert.match(noConfirmedShot.reviews[0].detail, /可能没有完整投篮/);
assert.match(noConfirmedShot.drill, /只包含一个完整投篮/);
assert.doesNotMatch(noConfirmedShot.headline, /动作没看全/);

const earlyDrop = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 20,
  shooting_side_reliability: { status: "SUPPORTED" },
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 0.2 },
});
assert.match(earlyDrop.headline, /投篮手/);
assert.match(earlyDrop.drill, /定住手腕/);
assert.doesNotMatch(earlyDrop.drill, /5 次|一组/);
assert.equal(earlyDrop.primary.code, "early_arm_drop");
assert.equal(earlyDrop.primary.rule.id, "REL-02");
assert.match(earlyDrop.impact, /随挥/);

const earlyBallSet = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 44,
  ball_loading_sequence: {
    status: "FLAGGED",
    classification: "early_ball_set_then_dip",
    early_lift: { start_frame: 14, end_frame: 24, body_heights: 0.31 },
    continued_loading: { start_frame: 25, end_frame: 36, ball_downward_return_body_heights: 0.16, knee_bend_deg: 41 },
    head_path: { status: "FLAGGED", start_frame: 25, end_frame: 36, furthest_frame: 31 },
  },
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 1 },
});
assert.equal(earlyBallSet.primary.code, "early_ball_set");
assert.equal(earlyBallSet.primary.rule.id, "CHAIN-03");
assert.equal(earlyBallSet.primary.rule.status, "PILOT_SINGLE");
assert.equal(earlyBallSet.reviews.find((item) => item.code === "ball_behind_head").rule.id, "PATH-02");
assert.equal(earlyBallSet.primary.stages.length, 3);
assert.equal(earlyBallSet.primary.stages[0].label, "第 15～25 帧");
assert.equal(earlyBallSet.primary.stages[1].label, "第 26～37 帧");
assert.equal(earlyBallSet.primary.stages[2].label, "第 38～45 帧");
assert.match(earlyBallSet.impact, /先抬球.*再下沉/);
assert.match(earlyBallSet.drill, /先开始屈膝/);
assert.match(earlyBallSet.ideal, /球和身体一起连续向上/);
const shareable = ui.shareableReportData({
  metadata: { fps: 30, width: 1280, height: 720 },
  action_sequence: { status: "AVAILABLE", release_frame: 44 },
  p_eye: { qualification: { status: "AVAILABLE" } },
  ball_trajectory_quality: { flight_trajectory_ready: false },
  release_measurement: { release_state: { qualification: "UNQUALIFIED" } },
  analysis_provenance: { report_schema_version: "test-schema", source_fingerprint: "abc123" },
}, earlyBallSet, "007.mp4");
const supportingExportPlan = {
  ...earlyBallSet,
  supportingResults: [
    { state: "observed", code: "follow", title: "随挥保持得不错", detail: "球离手后，投篮手仍在肩膀上方。" },
    { state: "withheld", title: "举手和下蹲", detail: "举手的开始没有拍全。" },
    { state: "withheld", title: "球路", detail: "篮球飞出画面了。" },
  ],
};
const supportingText = ui.supportingSummary(supportingExportPlan);
assert.match(supportingText, /其他值得留意的动作/);
assert.match(supportingText, /这一球的其他表现[\s\S]*球离手后，投篮手仍在肩膀上方/);
assert.match(supportingText, /这次还没看清的地方[\s\S]*举手的开始没有拍全[\s\S]*篮球飞出画面了/);
const supportingExport = ui.shareableReportData({}, supportingExportPlan).secondaryFindings;
assert.equal(supportingExport.filter(item => item.maturity.label === "这次没看清").length, 2);
assert.equal(supportingExport.find(item => item.title === "随挥保持得不错").maturity.label, "画面中能看到");
assert.equal(ui.supportingSummary({}), "");
assert.equal(shareable.fileName, "007.mp4");
assert.equal(shareable.conclusion.rule.id, "CHAIN-03");
assert.equal(shareable.conclusion.code, "early_ball_set");
assert.equal(shareable.conclusion.maturity.label, "初步判断");
assert.equal(shareable.evidence.ballIdentity, "CONFIRMED");
assert.equal(shareable.evidence.releaseConfirmed, true);
assert.equal(shareable.evidence.physicalMeasurementQualified, false);
assert.equal(shareable.provenance.report_schema_version, "test-schema");
const withheldShareable = ui.shareableReportData({
  action_sequence: { status: "WITHHELD", reason: "缺少可靠出手帧" },
  p_eye: { qualification: { status: "WITHHELD" } },
}, noConfirmedShot, "009.mp4");
assert.equal(withheldShareable.evidence.actionAvailable, false);
assert.equal(withheldShareable.evidence.releaseConfirmed, false);
assert.equal(withheldShareable.conclusion.maturity.label, "关键动作还没看清");
const rejectedShotShareable = ui.shareableReportData({
  action_sequence: { status: "WITHHELD_NO_SHOT" },
  p_eye: { status: "V3_APPLIED", qualification: { status: "AVAILABLE" } },
  ball_trajectory_quality: { flight_trajectory_ready: true },
}, noConfirmedShot);
assert.equal(rejectedShotShareable.evidence.ballIdentity, "CANDIDATE_ONLY");
assert.equal(rejectedShotShareable.evidence.trajectoryReady, false);
const candidateOnlyShareable = ui.shareableReportData({
  action_sequence: { status: "AVAILABLE", release_frame: 44 },
  p_eye: { qualification: { status: "WITHHELD" } },
  ball_trajectory_quality: { flight_trajectory_ready: true },
  release_measurement: { release_state: { qualification: "HIGH" } },
}, earlyBallSet, "candidate.mp4");
assert.equal(candidateOnlyShareable.evidence.ballIdentity, "CANDIDATE_ONLY");
assert.equal(candidateOnlyShareable.evidence.releaseConfirmed, false);
assert.equal(candidateOnlyShareable.evidence.trajectoryReady, false);
assert.equal(candidateOnlyShareable.evidence.physicalMeasurementQualified, false);
const derekEvidenceContract = {
  status: "V3_APPLIED", execution_status: "V3_APPLIED", evidence_status: "WITHHELD", publishable: false,
  qualification: { status: "WITHHELD" },
};
assert.equal(ui.ballIdentityStatus(derekEvidenceContract, { status: "AVAILABLE" }), "CANDIDATE_ONLY");
const standardEvidenceContract = {
  status: "V3_APPLIED", execution_status: "V3_APPLIED", evidence_status: "AVAILABLE", publishable: true,
  qualification: { status: "AVAILABLE" },
};
assert.equal(ui.ballIdentityStatus(standardEvidenceContract, { status: "AVAILABLE" }), "CONFIRMED");
assert.equal(ui.qualification({
  status: "UNRELIABLE", release_event_status: "AVAILABLE", publishable: false,
  release_state: { status: "UNRELIABLE", qualification: "UNQUALIFIED", speed_mps: null },
}), "UNQUALIFIED");
assert.equal(ui.qualification({
  status: "AVAILABLE", release_event_status: "AVAILABLE", publishable: true,
  release_state: { status: "AVAILABLE", qualification: "HIGH", speed_mps: 7.9 },
}), "HIGH");
const addedPilotCases = [
  {
    field: "pre_release_motion_pause",
    value: { status: "FLAGGED", start_frame: 21, end_frame: 25, duration_ms: 133 },
    code: "pre_release_pause", rule: "TEMPO-01", title: /停了一下/,
  },
  {
    field: "late_ball_lift_sequence",
    value: { status: "FLAGGED", start_frame: 20, body_rise_frame: 27, ball_catch_up_frame: 34 },
    code: "late_ball_lift", rule: "CHAIN-05", title: /球随后才跟上/,
  },
  {
    field: "post_release_elbow_extension",
    value: { status: "FLAGGED", release_angle_deg: 139, continued_extension_deg: 5, max_extension_frame: 48 },
    code: "incomplete_arm_extension", rule: "REL-03", title: /没有继续充分伸展/,
  },
];
for (const item of addedPilotCases) {
  const result = ui.coachPlan({ status: "AVAILABLE", release_frame: 44,
    shooting_side_reliability: { status: "SUPPORTED" }, [item.field]: item.value });
  assert.equal(result.primary.code, item.code);
  assert.equal(result.primary.rule.id, item.rule);
  assert.match(result.headline, item.title);
  assert.ok(result.impact.length > 20);
  assert.ok(result.ideal.length > 20);
}
const ambiguousShootingArm = {
  status: "AVAILABLE", release_frame: 44,
  shooting_side_reliability: { status: "UNCERTAIN" },
  post_release_elbow_extension: addedPilotCases[2].value,
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: .2, median_elbow_angle_deg: 130 },
};
assert.equal(ui.coachPlan(ambiguousShootingArm).reviews.some(item =>
  ["incomplete_arm_extension", "early_arm_drop"].includes(item.code)), false);
assert.equal(ui.coachPlan({ ...ambiguousShootingArm, shooting_side_reliability: undefined }).reviews.some(item =>
  ["incomplete_arm_extension", "early_arm_drop"].includes(item.code)), false);
const singleShotPostReleaseDrift = ui.coachPlan({
  status: "AVAILABLE", release_frame: 44,
  pose_view_context: { status: "SIDE_OR_FRONT" },
  post_release_lateral_drift: { status: "FLAGGED", body_heights: 0.11, start_frame: 44, end_frame: 55 },
});
assert.equal(singleShotPostReleaseDrift.primary.code, "maintain");
assert.equal(singleShotPostReleaseDrift.reviews.some((item) => item.code === "post_release_drift"), false);
const substantialSingleShotDrift = ui.coachPlan({
  status: "AVAILABLE", release_frame: 44,
  camera_motion: { status: "STABLE" },
  pose_view_context: { status: "SIDE_OR_FRONT" },
  post_release_lateral_drift: { status: "FLAGGED", body_heights: 0.61, start_frame: 44, end_frame: 59 },
});
assert.equal(substantialSingleShotDrift.primary.code, "post_release_drift");
assert.equal(substantialSingleShotDrift.primary.rule.id, "BAL-04");
for (const cameraStatus of ["MOVING", "UNKNOWN"]) {
  const cameraConfounded = ui.coachPlan({
    status: "AVAILABLE", release_frame: 44,
    pose_view_context: { status: "SIDE_OR_FRONT" },
    camera_motion: { status: cameraStatus },
    post_release_lateral_drift: { status: "FLAGGED", body_heights: .61, start_frame: 44, end_frame: 59 },
  });
  assert.notEqual(cameraConfounded.primary.code, "post_release_drift");
}
assert.match(substantialSingleShotDrift.impact, /有意向前跳/);
assert.doesNotMatch(substantialSingleShotDrift.impact, /力量传导不足/);
const observedOnly = ui.coachPlan({
  status: "AVAILABLE", release_frame: 44,
  pre_release_motion_pause: { status: "OBSERVED" },
  late_ball_lift_sequence: { status: "OBSERVED" },
  post_release_elbow_extension: { status: "OBSERVED" },
  post_release_lateral_drift: { status: "OBSERVED" },
  pre_release_ball_path: { status: "OBSERVED" },
});
assert.equal(observedOnly.primary.code, "maintain");
const singleShotPathOnly = ui.coachPlan({
  status: "AVAILABLE", release_frame: 44,
  pre_release_ball_path: { status: "FLAGGED", start_frame: 18, end_frame: 44, furthest_frame: 31, cross_track_deviation_body_heights: 0.13 },
});
assert.equal(singleShotPathOnly.primary.code, "maintain");
assert.equal(singleShotPathOnly.reviews.some((item) => item.code === "ball_path_detour"), false);
const existingStillFirst = ui.coachPlan({
  ...earlyBallSet,
  status: "AVAILABLE",
  release_frame: 44,
  ball_loading_sequence: {
    status: "FLAGGED", classification: "early_ball_set_then_dip",
    early_lift: { start_frame: 14, end_frame: 24 },
    continued_loading: { start_frame: 25, end_frame: 36 },
    head_path: { status: "FLAGGED", start_frame: 25, end_frame: 36, furthest_frame: 31 },
  },
  pre_release_motion_pause: { status: "FLAGGED", start_frame: 30, end_frame: 34, duration_ms: 133 },
  pre_release_ball_path: { status: "FLAGGED", start_frame: 24, end_frame: 44, furthest_frame: 31, cross_track_deviation_body_heights: 0.13 },
});
assert.equal(existingStillFirst.primary.code, "early_ball_set");
assert.ok(!existingStillFirst.reviews.some((item) => item.code === "ball_path_detour"));

const movingShot = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 50,
  deepest_knee_bend: { frame_index: 34 },
  loading_to_release_pelvis_sway_body_heights: 0.292,
  series: [
    { frame_index: 34, time_s: 34 / 30, knee_angle_deg: 120, elbow_angle_deg: 110, torso_lean_deg: 9 },
    { frame_index: 42, time_s: 42 / 30, knee_angle_deg: 145, elbow_angle_deg: 135, torso_lean_deg: 12 },
    { frame_index: 50, time_s: 50 / 30, knee_angle_deg: 170, elbow_angle_deg: 165, torso_lean_deg: 16 },
  ],
});
assert.equal(movingShot.primary.code, "moving_shot_context");
assert.match(movingShot.headline, /明显横移/);
assert.doesNotMatch(movingShot.headline, /横移过多|不同步/);
assert.match(movingShot.impact, /可能来自收球脚步或站位调整/);
assert.equal(movingShot.primary.startFrame, 34);
assert.doesNotMatch(movingShot.primary.detail, /连续脚步|助跑/);

const approachShot = ui.coachPlan({
  status: "AVAILABLE", release_frame: 51,
  phases: [{ key: "loading", start_frame: 21, end_frame: 39 }],
  deepest_knee_bend: { frame_index: 39 },
  loading_to_release_pelvis_sway_body_heights: 0.09,
  series: Array.from({ length: 31 }, (_, index) => ({
    frame_index: index + 21, time_s: (index + 21) / 30,
    pelvis_x_px: 144 + Math.min(index, 18) * 4.4, body_height_px: 145,
  })),
});
assert.equal(approachShot.primary.code, "moving_shot_context");
assert.equal(approachShot.primary.startFrame, 21);
assert.doesNotMatch(approachShot.primary.detail, /连续脚步|助跑/);

const shortLoadingMovingGather = ui.coachPlan({
  status: "AVAILABLE", release_frame: 45,
  phases: [{ key: "loading", start_frame: 20, end_frame: 28 }],
  deepest_knee_bend: { frame_index: 28 },
  loading_to_release_pelvis_sway_body_heights: 0.179,
  series: Array.from({ length: 31 }, (_, index) => ({
    frame_index: index + 15, time_s: (index + 15) / 30,
    pelvis_x_px: 601 + Math.min(index, 13) * 3.5, body_height_px: 89,
  })),
});
assert.equal(shortLoadingMovingGather.primary.code, "moving_shot_context");
assert.equal(shortLoadingMovingGather.primary.startFrame, 15);

const releasePose = { keypoints: Array.from({ length: 17 }, (_, index) => ({
  x: 100, y: index === 0 ? 300 : index >= 15 ? 400 : 350, confidence: 1,
})) };
const reattachedBall = ui.detectReleaseTrackReattachment({ release_frame: 25 }, [
  { frame_index: 20, center_x_px: 160, center_y_px: 350, selected_ball_observation: { confidence: 0.8 }, pose: releasePose },
  { frame_index: 23, center_x_px: 106, center_y_px: 350, selected_ball_observation: { confidence: 0.6 }, pose: releasePose },
  { frame_index: 25, center_x_px: 165, center_y_px: 350, selected_ball_observation: { confidence: 0.8 }, pose: releasePose },
]);
assert.equal(reattachedBall.status, "UNSTABLE");
assert.equal(ui.coordinationV2Plan({ status: "AVAILABLE", release_frame: 25, release_track_consistency: reattachedBall }).status, "WITHHELD");

const poseOnlyFallback = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 58, release_event_status: "UNVERIFIED_FALLBACK",
  deepest_knee_bend: { frame_index: 49, angle_deg: 100.5 },
  series: Array.from({ length: 31 }, (_, index) => ({
    frame_index: 28 + index,
    knee_angle_deg: index === 21 ? 100.5 : 145,
    torso_lean_deg: index === 21 ? 17.1 : 10,
  })),
}, false);
assert.equal(poseOnlyFallback.status, "POSE_ONLY");
assert.equal(poseOnlyFallback.primary.frameIndex, 49);
assert.match(poseOnlyFallback.primary.detail, /17\.1°/);
assert.match(poseOnlyFallback.primary.detail, /相对画面竖直方向/);
assert.match(poseOnlyFallback.primary.detail, /解释不了发力和命中/);
assert.doesNotMatch(poseOnlyFallback.primary.detail, /已确认离手/);
assert.equal(ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 58, release_event_status: "UNVERIFIED_FALLBACK",
  deepest_knee_bend: { frame_index: 49, angle_deg: 100.5 },
  series: Array.from({ length: 20 }, (_, index) => ({ frame_index: 30 + index, knee_angle_deg: 145, torso_lean_deg: 11 })),
}, true).status, "POSE_ONLY");

const poseOnlySwitchedShooter = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 58,
  pose_identity_continuity: { status: "UNSTABLE", start_frame: 30, end_frame: 31 },
  deepest_knee_bend: { frame_index: 49, angle_deg: 100.5 },
  series: Array.from({ length: 31 }, (_, index) => ({ frame_index: 28 + index, knee_angle_deg: 145, torso_lean_deg: 12 })),
}, false);
assert.equal(poseOnlySwitchedShooter.status, "WITHHELD");
assert.match(poseOnlySwitchedShooter.headline, /没能连续跟住投篮者/);
const poseOnlyAmbiguousShooter = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 58,
  pose_identity_continuity: { status: "UNSTABLE", start_frame: 35, end_frame: 35, basis: "ambiguous_shooter" },
  deepest_knee_bend: { frame_index: 49, angle_deg: 100.5 },
  series: Array.from({ length: 31 }, (_, index) => ({ frame_index: 28 + index, knee_angle_deg: 145, torso_lean_deg: 12 })),
}, false);
assert.equal(poseOnlyAmbiguousShooter.status, "WITHHELD");
assert.match(poseOnlyAmbiguousShooter.reviews[0].detail, /几个人的动作接近/);

const switchedShooter = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 35,
  pose_identity_continuity: { status: "UNSTABLE", start_frame: 23, end_frame: 24 },
  loading_to_release_pelvis_sway_body_heights: 0.452,
});
assert.equal(switchedShooter.status, "WITHHELD");
assert.equal(switchedShooter.primary, null);
assert.match(switchedShooter.headline, /没能连续跟住投篮者/);
assert.match(switchedShooter.drill, /未经剪切/);
const oneFrameSwitch = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 58,
  pose_identity_continuity: { status: "UNSTABLE", start_frame: 28, end_frame: 29, basis: "one_frame_pelvis_jump" },
  loading_to_release_pelvis_sway_body_heights: 4.2,
});
assert.equal(oneFrameSwitch.status, "WITHHELD");
assert.match(oneFrameSwitch.reviews[0].detail, /相邻两帧标出的身体中心相差/);
const reacquiredShooter = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 40,
  pose_identity_continuity: { status: "UNSTABLE", start_frame: 22, end_frame: 22, basis: "tracker_reacquired" },
});
assert.match(reacquiredShooter.reviews[0].detail, /中间一段没跟住投篮者/);
const distantShooter = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 40,
  subject_height_frame_fraction: 0.15,
});
assert.equal(distantShooter.status, "WITHHELD");
assert.equal(distantShooter.primary, null);
assert.match(distantShooter.headline, /人物在画面里太小/);
assert.match(distantShooter.impact, /暂时判断不了动作/);
const reversedLoadingPhasePlan = ui.coordinationV2Plan({
  status: "AVAILABLE", release_frame: 32,
  phases: [{ key: "loading", start_frame: 19, end_frame: 2 }],
  loading_to_release_pelvis_sway_body_heights: 0.183,
  series: [],
});
assert.equal(reversedLoadingPhasePlan.status, "WITHHELD");
assert.match(reversedLoadingPhasePlan.headline, /没看准下蹲从哪里开始/);
assert.doesNotMatch(reversedLoadingPhasePlan.headline, /横移/);

assert.equal(ui.ballIdentityStatus({ qualification: { status: "AVAILABLE" } }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_APPLIED", qualification: { status: "AVAILABLE" } }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_APPLIED", qualification: { status: "AVAILABLE" } }, { status: "WITHHELD_NO_SHOT" }), "CANDIDATE_ONLY");
assert.equal(ui.ballIdentityStatus({ status: "V3_APPLIED", qualification: { status: "AVAILABLE" } }, { status: "AVAILABLE" }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_DUAL_WRIST_RELEASE_FALLBACK", qualification: { status: "AVAILABLE" } }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_OPPOSITE_ARM_ACTION_RETRY", qualification: { status: "AVAILABLE" }, publishable: true }, { status: "AVAILABLE" }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_OPPOSITE_ARM_ACTION_RETRY", qualification: { status: "AVAILABLE" }, publishable: false }, { status: "AVAILABLE" }), "CANDIDATE_ONLY");
assert.equal(ui.ballIdentityStatus({ status: "V3_POSE_EVENT_ACTION_RETRY", qualification: { status: "AVAILABLE" }, publishable: true }, { status: "AVAILABLE" }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_POSE_EVENT_ACTION_RETRY", qualification: { status: "AVAILABLE" }, publishable: false }, { status: "AVAILABLE" }), "CANDIDATE_ONLY");
assert.equal(ui.ballIdentityStatus({ status: "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2", qualification: { status: "AVAILABLE" }, publishable: true }, { status: "AVAILABLE" }), "CONFIRMED");
assert.equal(ui.ballIdentityStatus({ status: "V3_MATCHING_EPOCH_PRESERVED_STRONGER_AVAILABLE_A2", qualification: { status: "AVAILABLE" }, publishable: false }, { status: "AVAILABLE" }), "CANDIDATE_ONLY");
assert.equal(ui.releaseEventLabel({ publishable: true, release_epoch_frames: [115, 118] }, { release_frame: 118 }), "离手约第116～119帧");
assert.equal(ui.releaseEventLabel({ publishable: false, release_epoch_frames: [115, 118] }, { release_frame: 118 }), "离手附近");
assert.equal(ui.releaseEventLabel({ publishable: true, release_epoch_frames: [115, 118] }, { release_frame: 117 }), "离手附近");
assert.equal(ui.ballIdentityStatus({ status: "PRESERVED_A2_NO_STRONG_DIRECT_ANCHOR", qualification: { status: "AVAILABLE" } }), "CANDIDATE_ONLY");
assert.equal(ui.ballIdentityStatus({ status: "ERROR_FALLBACK_TO_LEGACY_EYE", qualification: { status: "AVAILABLE" } }), "CANDIDATE_ONLY");
assert.equal(ui.ballIdentityStatus({ qualification: { status: "WITHHELD" } }), "CANDIDATE_ONLY");
assert.equal(ui.ballIdentityStatus(null), "LEGACY_UNVERIFIED");

const movingPose = (wristX) => ({ keypoints: Array.from({ length: 17 }, (_, index) => ({
  x: index === 9 ? wristX : index === 10 ? wristX + 10 : 50,
  y: index === 0 ? 20 : index === 15 || index === 16 ? 220 : 100,
  confidence: 0.9,
})) });
const movingFrames = [
  { frame_index: 26, center_x_px: 100, center_y_px: 100, selected_ball_observation: true, pose: movingPose(30) },
  { frame_index: 27, center_x_px: 100, center_y_px: 100, selected_ball_observation: true, pose: movingPose(30) },
  { frame_index: 29, center_x_px: 100, center_y_px: 100, selected_ball_observation: true, pose: movingPose(96) },
  { frame_index: 30, center_x_px: 100, center_y_px: 100, selected_ball_observation: true, pose: movingPose(98) },
];
assert.equal(ui.detectMovingShotCollectionStart({ release_frame: 35 }, movingFrames), 29);

const viewFrame = (frame_index, rear) => ({
  frame_index,
  pose: { keypoints: Array.from({ length: 17 }, (_, index) => {
    const x = rear
      ? ({ 3: 30, 4: 70, 5: 40, 6: 80, 11: 45, 12: 75 }[index] ?? 55)
      : ({ 3: 70, 4: 30, 5: 80, 6: 40, 11: 75, 12: 45 }[index] ?? 55);
    return { x, y: index < 5 ? 40 : index < 11 ? 100 : 170, confidence: 0.9 };
  }) },
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, Array.from({ length: 12 }, (_, i) => viewFrame(9 + i, true))).status, "REAR_VIEW");
const frontFrames = Array.from({ length: 12 }, (_, i) => viewFrame(9 + i, false));
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, frontFrames).status, "FRONT_VIEW");
const sideFaceWithOpenTorso = frontFrames.map(frame => {
  const copy = structuredClone(frame);
  copy.pose.keypoints[0].x = copy.pose.keypoints[4].x;
  return copy;
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, sideFaceWithOpenTorso).status, "OBLIQUE_OR_UNCERTAIN", "Visible left/right ears and an open torso alone do not prove a frontal shooting view");
assert.notEqual(ui.coordinationV2Plan({ status: "AVAILABLE", release_frame: 20,
  pose_view_context: ui.detectPoseViewContext({ release_frame: 20 }, sideFaceWithOpenTorso),
}).primary?.code, "front_view_context");
assert.match(ui.viewScopeNotice({ status: "AVAILABLE", release_frame: 20 }, frontFrames, { view: "side" }).detail, /偏正面/);
assert.doesNotMatch(JSON.stringify(ui.viewScopeNotice({ status: "AVAILABLE", release_frame: 20 }, frontFrames, { view: "side" })), /系统看到|本次只发布|篮球身份/);
assert.equal(ui.coachPlan({ status: "AVAILABLE", release_frame: 20, pose_view_context: { status: "FRONT_VIEW" } }).primary.code, "front_view_context");
const frontFollowPlan = ui.coordinationV2Plan({status:"AVAILABLE",release_frame:20,pose_view_context:{status:"FRONT_VIEW"},
  phases:[{key:"follow_through",start_frame:23,end_frame:29}],follow_through_arm_evidence:{sample_count:7,wrist_above_shoulder_fraction:1}},true);
assert.equal(frontFollowPlan.status,"CONTEXT_ONLY");
assert.equal(ui.playerReport(frontFollowPlan).supporting.find(item=>item.code==="view_follow_through").state,"observed");
assert.match(ui.playerReport(frontFollowPlan).supporting.find(item=>item.code==="view_follow_through").detail,/手指用了多少力.*还看不出/);
const sideProfileWithRearOrderedBody = Array.from({ length: 12 }, (_, i) => {
  const frame = viewFrame(9 + i, true);
  frame.pose.keypoints[0].x = 100;
  return frame;
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, sideProfileWithRearOrderedBody).status, "OBLIQUE_OR_UNCERTAIN");
const restrictedScope = ui.viewScopeNotice({ status: "AVAILABLE", release_frame: 20 }, sideProfileWithRearOrderedBody, { view: "side" });
assert.match(restrictedScope.title, /先看动作顺序/);
assert.doesNotMatch(restrictedScope.detail, /机位偏离|机位不稳定/);
assert.match(restrictedScope.allowed, /动作的大致顺序/);
assert.match(restrictedScope.withheld, /肘膝角度/);
assert.match(ui.viewScopeNotice({status:"AVAILABLE",release_frame:20},frontFrames,{view:"side"},false).allowed,/篮球与离手还没确认/);
const panningNotice = ui.viewScopeNotice({ status:"AVAILABLE", release_frame:20, camera_motion:{status:"MOVING"},
  post_release_lateral_drift:{status:"FLAGGED",body_heights:.3} }, frontFrames, {view:"side"});
assert.match(panningNotice.detail, /镜头移动影响.*身体实际移动.*分不清/);
assert.doesNotMatch(panningNotice.detail, /系统看到|本次只发布/);
assert.doesNotMatch(ui.viewScopeNotice({ status:"AVAILABLE", release_frame:20, camera_motion:{status:"MOVING"},
  post_release_lateral_drift:{status:"FLAGGED",body_heights:.08} }, frontFrames, {view:"side"}).detail,
  /镜头移动影响/, "Small on-screen drift should not headline a camera warning");
const turnsBackForRelease = Array.from({ length: 21 }, (_, i) => viewFrame(i, i >= 9));
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, turnsBackForRelease).status, "REAR_VIEW");
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, turnsBackForRelease).view_basis, "release_window_body_order");
const narrowSideFrames = Array.from({ length: 12 }, (_, i) => {
  const frame = viewFrame(9 + i, true);
  for (const [index, x] of [[3, 50], [4, 56], [5, 50], [6, 58], [11, 51], [12, 57]]) {
    frame.pose.keypoints[index].x = x;
  }
  return frame;
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, narrowSideFrames).status, "SIDE_OR_FRONT");
const rearWithCollapsedReleasePose = Array.from({ length: 16 }, (_, i) => {
  const frame = viewFrame(5 + i, true);
  if (i >= 9) {
    for (const [index, x] of [[3, 50], [4, 56], [5, 52], [6, 59], [11, 53], [12, 59]]) {
      frame.pose.keypoints[index].x = x;
    }
    frame.pose.keypoints[0].x = 100;
  }
  return frame;
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, rearWithCollapsedReleasePose).status, "REAR_VIEW");
const rearWithSomeFaceFalsePositives = Array.from({ length: 16 }, (_, i) => {
  const frame = viewFrame(5 + i, true);
  if (i < 7) frame.pose.keypoints[0].x = 100;
  if (i >= 12) {
    for (const [index, x] of [[3, 50], [4, 56], [5, 52], [6, 59], [11, 53], [12, 59]]) {
      frame.pose.keypoints[index].x = x;
    }
  }
  return frame;
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, rearWithSomeFaceFalsePositives).status, "REAR_VIEW");

const rearWithoutRightEar = Array.from({ length: 12 }, (_, i) => {
  const frame = viewFrame(9 + i, true);
  frame.pose.keypoints[4].confidence = 0.1;
  return frame;
});
assert.equal(ui.detectPoseViewContext({ release_frame: 20 }, rearWithoutRightEar).status, "REAR_VIEW");

const torsoEvidence = ui.evidenceSpec("loading_torso_lean", "right");
assert.ok(torsoEvidence.segments.some(([a, b]) => a === 14 && b === 16));
assert.ok(torsoEvidence.focusSegments.every(([a, b]) => [5, 6, 11, 12].includes(a) && [5, 6, 11, 12].includes(b)));

const uncertainTorsoPlan = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 30,
  pose_view_context: { status: "UNCERTAIN" },
  series: Array.from({ length: 20 }, (_, frame_index) => ({ frame_index, torso_lean_deg: 5 + frame_index })),
  deepest_knee_bend: { frame_index: 19 },
});
assert.equal(uncertainTorsoPlan.reviews.some((item) => item.code === "loading_torso_lean"), false);

const loadingFrames = Array.from({ length: 23 }, (_, offset) => {
  const frameIndex = 14 + offset;
  const relativeBallY = frameIndex <= 24 ? -20 - (frameIndex - 14) * 4 : -60 + (frameIndex - 24) * (20 / 12);
  const keypoints = Array.from({ length: 17 }, () => ({ x: 50, y: 100, confidence: 1 }));
  keypoints[0].y = 100;
  keypoints[5].y = 160;
  keypoints[6].y = 160;
  keypoints[11].y = 200;
  keypoints[12].y = 200;
  keypoints[15].y = 300;
  keypoints[16].y = 300;
  return { frame_index: frameIndex, selected_ball_observation: true, center_x_px: 50, center_y_px: 200 + relativeBallY, pose: { keypoints } };
});
const detectedLoading = ui.detectBallLoadingSequence({
  release_frame: 44,
  phases: [{ key: "loading", start_frame: 24 }],
  deepest_knee_bend: { frame_index: 36, angle_deg: 130 },
  series: [{ frame_index: 24, knee_angle_deg: 172 }],
}, loadingFrames);
assert.equal(detectedLoading.status, "FLAGGED");
assert.deepEqual([detectedLoading.early_lift.start_frame, detectedLoading.early_lift.end_frame], [14, 24]);
assert.deepEqual([detectedLoading.continued_loading.start_frame, detectedLoading.continued_loading.end_frame], [25, 36]);
const waistLoading = ui.detectBallLoadingSequence({
  release_frame: 44,
  phases: [{ key: "loading", start_frame: 24 }],
  deepest_knee_bend: { frame_index: 36, angle_deg: 130 },
  series: [{ frame_index: 24, knee_angle_deg: 172 }],
}, loadingFrames.map((frame) => ({
  ...frame,
  pose: { keypoints: frame.pose.keypoints.map((point, index) => index === 5 || index === 6 ? { ...point, y: 100 } : point) },
})));
assert.equal(waistLoading.status, "OBSERVED");
const reversedLoading = ui.detectBallLoadingSequence({
  release_frame: 44,
  phases: [{ key: "loading", start_frame: 24 }],
  deepest_knee_bend: { frame_index: 36, angle_deg: 130 },
  series: [{ frame_index: 24, knee_angle_deg: 172 }],
}, loadingFrames.map((frame) => ({ ...frame, center_y_px: frame.frame_index <= 18 ? 160 : 220 })));
assert.equal(reversedLoading.status, "OBSERVED");

const lowerFirst = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 30,
  loading_to_release_motion: { knee_extension_deg: 28 },
  peak_elbow_extension: { frame_index: 31 },
  knee_to_elbow_peak_ms: 167,
});
assert.equal(lowerFirst.primary.rule.id, "CHAIN-01");

const upperFirst = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 30,
  loading_to_release_motion: { knee_extension_deg: 28 },
  peak_elbow_extension: { frame_index: 26 },
  knee_to_elbow_peak_ms: -167,
});
assert.equal(upperFirst.primary.rule.id, "CHAIN-02");

const recoverySeries = Array.from({ length: 32 }, (_, offset) => {
  const frame = 30 + offset;
  const knee = frame <= 38 ? 132 : Math.min(178, 132 + (frame - 38) * 7.5);
  let elbow = frame <= 39 ? 112 : Math.min(164, 112 + (frame - 39) * 9);
  if (frame >= 54) elbow = 164 - (frame - 54) * 8;
  if (frame === 61) elbow = 150;
  return { frame_index: frame, time_s: frame / 30, knee_angle_deg: knee, elbow_angle_deg: elbow, torso_lean_deg: 8 };
});
const postReleaseRecovery = ui.coachPlan({
  status: "AVAILABLE",
  release_frame: 46,
  loading_to_release_motion: { knee_extension_deg: 30 },
  deepest_knee_bend: { frame_index: 38, angle_deg: 132 },
  series: recoverySeries,
  peak_knee_extension: { frame_index: 44, relative_to_release_ms: -67 },
  peak_elbow_extension: { frame_index: 60, relative_to_release_ms: 467 },
  knee_to_elbow_peak_ms: 534,
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 1 },
});
assert.ok(!postReleaseRecovery.reviews.some((item) => item.code === "chain_timing"));
assert.ok(postReleaseRecovery.strengths.some((item) => item.title.includes("腿部和投篮臂")));

const nearStraightShot = {
  status: "AVAILABLE",
  release_frame: 45,
  loading_to_release_motion: { knee_extension_deg: 3.6, elbow_extension_deg: 26.3 },
  deepest_knee_bend: { frame_index: 15, angle_deg: 173.2 },
  peak_knee_extension: { frame_index: 24, relative_to_release_ms: -700 },
  peak_elbow_extension: { frame_index: 44, relative_to_release_ms: -33 },
  knee_to_elbow_peak_ms: 667,
};
assert.ok(!ui.coachPlan(nearStraightShot).reviews.some((item) => item.code === "chain_timing"));
assert.match(ui.coachingChecklist(nearStraightShot)[1].interpretation, /膝部变化太小/);
assert.ok(!ui.buildCoachEvidencePackage({}, nearStraightShot, ui.coachPlan(nearStraightShot)).facts.some((fact) => fact.id === "knee_elbow_peak_gap"));

const emptyTrack = ui.trackStatus(
  { status: "ok", requested_frame_count: 19, detection_frame_count: 0, missing_frame_count: 19 },
  unqualified,
);
assert.equal(emptyTrack.label, "没有完整路线");

const partialTrack = ui.trackStatus(
  { status: "ok", requested_frame_count: 19, detection_frame_count: 5, missing_frame_count: 14 },
  unqualified,
);
assert.equal(partialTrack.label, "路线不完整");

const chainEvidence = ui.evidenceSpec("chain_timing", "right");
assert.equal(chainEvidence.title, "腿部和投篮臂的先后顺序");
assert.ok(chainEvidence.joints.includes(10));
assert.ok(chainEvidence.joints.includes(15));
assert.deepEqual(chainEvidence.events, ["knee", "release", "elbow"]);

const loadingEvidence = ui.evidenceSpec("early_ball_set", "left");
assert.equal(loadingEvidence.title, "抬球与下沉顺序");
assert.equal(loadingEvidence.ball, true);

const armEvidence = ui.evidenceSpec("early_arm_drop", "left");
assert.deepEqual(armEvidence.focusJoints.slice(0, 3), [5, 7, 9]);
assert.ok(armEvidence.joints.includes(15));

const movingEvidence = ui.evidenceSpec("moving_shot_context", "right");
assert.equal(movingEvidence.title, "收球、脚步与出手");

const coordinationAction = {
  status: "AVAILABLE",
  release_frame: 44,
  pose_view_context: { status: "SIDE_OR_FRONT" },
  phases: [
    { key: "loading", start_frame: 14, end_frame: 36 },
    { key: "upward_drive", start_frame: 36, end_frame: 43 },
    { key: "release", start_frame: 44, end_frame: 46 },
  ],
  ball_loading_sequence: {
    status: "FLAGGED",
    classification: "early_ball_set_then_dip",
    early_lift: { start_frame: 14, end_frame: 24, body_heights: 0.3 },
    continued_loading: { start_frame: 25, end_frame: 36, ball_downward_return_body_heights: 0.15 },
  },
  pre_release_motion_pause: { status: "OBSERVED" },
  late_ball_lift_sequence: { status: "OBSERVED" },
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 0.8 },
  peak_knee_extension: { frame_index: 38, relative_to_release_ms: -200 },
  peak_elbow_extension: { frame_index: 43, relative_to_release_ms: -33 },
  series: [],
  coordination_v2: {
    phases: [{ key: "loading", start_frame: 14, end_frame: 36 }],
    metrics: { pelvis_vertical_motion: { status: "OBSERVED_2D_PROXY" } },
  },
};
const coordinationPlan = ui.coordinationV2Plan(coordinationAction);
const angleAction = {
  ...coordinationAction,
  release_event_status: "CONFIRMED_P_EYE_INTERVAL",
  timing_quality: { supports_physical_timing: true },
  shooting_side_reliability: { status: "SUPPORTED" },
  deepest_knee_bend: { frame_index: 36, angle_deg: 120 },
  loading_to_release_motion: { knee_extension_deg: 35 },
  release_elbow_angle_deg: 170,
  loading_to_release_torso_lean_change_deg: 8,
  series: [{ frame_index: 36, knee_angle_deg: 120 }],
  coordination_v2: { timeline: [
    { key: "loading_onset", frame_index: 14, relative_to_release_ms: -1000 },
    { key: "deepest_loading", frame_index: 36, relative_to_release_ms_range: [-280, -240] },
    { key: "knee_extension_peak", frame_index: 38 },
    { key: "elbow_extension_peak", frame_index: 43 },
    { key: "release", frame_index: 44, relative_to_release_ms: 0 },
    { key: "pelvis_apex", frame_index: 47, relative_to_release_ms: 100 },
  ], metrics: { knee_to_elbow_peak_ms: 167 } },
};
const lowFrame = {
  frame_index: 36, selected_ball_observation: { center_y_px: 120 },
  pose: { pose_observation_type: "OBSERVED_MODEL_POSE", keypoints: Array.from({ length: 17 }, (_, i) => ({ y: i === 0 ? 100 : 140, confidence: 0.9 })) },
};
const angleReport = { action_sequence: angleAction, dense_ball_observations: { frames: [lowFrame] } };
const angles = ui.shotAnalysisAngles(angleReport);
assert.equal(angles.length, 8);
assert.match(angles.find(item => item.title === "动作先后").observation, /离手前约 1000 毫秒/);
assert.match(angles.find(item => item.title === "下蹲与回升").observation, /240～280 毫秒/);
assert.match(angles.find(item => item.title === "最低点的球位").observation, /脸与肩之间/);
assert.match(angles.find(item => item.title === "出手与身体上升").observation, /离手后约 100 毫秒/);
assert.ok(angles.every(item => Number.isFinite(item.frameIndex)));
assert.ok(angles.every(item => Number.isFinite(item.startFrame) && item.startFrame <= item.frameIndex && item.endFrame >= item.frameIndex));
assert.equal(angles.find(item => item.title === "球和腿的配合").startFrame, 14);
assert.deepEqual(angles.filter(item => ["最低点的球位", "出手时的手臂", "出手与身体上升"].includes(item.title)).map(item => [item.startFrame, item.endFrame]), [[32, 40], [38, 50], [36, 51]]);
for (const patch of [
  { status: "UNAVAILABLE" }, { pose_identity_continuity: { status: "UNSTABLE" } },
  { release_track_consistency: { status: "UNSTABLE" } }, { subject_height_frame_fraction: 0.1 },
  { pose_view_context: { status: "FRONT_VIEW" } }, { pose_view_context: { status: "REAR_VIEW" } },
  { timing_quality: { supports_physical_timing: false } }, { release_event_status: "UNVERIFIED_FALLBACK" },
]) assert.deepEqual(ui.shotAnalysisAngles(angleReport, { ...angleAction, ...patch }), []);
assert.deepEqual(ui.shotAnalysisAngles(angleReport, angleAction, false), []);
assert.ok(!ui.shotAnalysisAngles(angleReport, { ...angleAction, shooting_side_reliability: { status: "UNCERTAIN" } }).some(item => /手臂|投篮臂/.test(item.title)));
assert.ok(!ui.shotAnalysisAngles(angleReport, { ...angleAction, loading_to_release_motion: { knee_extension_deg: 2 } }).some(item => item.title === "腿和投篮臂的衔接"));
assert.ok(!ui.shotAnalysisAngles(angleReport, { ...angleAction, deepest_knee_bend: { frame_index: 42, angle_deg: 120 } }).some(item => item.title === "腿和投篮臂的衔接"));
assert.doesNotMatch(JSON.stringify(ui.shotAnalysisAngles(angleReport, { ...angleAction, timing_quality: undefined })), /\d.*毫秒/);
for (const pose of [{ ...lowFrame.pose, pose_observation_type: "ESTIMATED_SHORT_GAP" }, { ...lowFrame.pose, keypoints: [] }]) {
  assert.ok(!ui.shotAnalysisAngles({ ...angleReport, dense_ball_observations: { frames: [{ ...lowFrame, pose }] } }).some(item => item.title === "最低点的球位"));
}
assert.doesNotThrow(() => ui.shotAnalysisAngles(angleReport, { ...angleAction, ball_loading_sequence: { status: "FLAGGED", classification: "early_ball_set_then_dip" } }));
const storyboardFrames = Array.from({ length: 38 }, (_, index) => ({ frame_index: index + 14, image_data_url: `frame-${index}` }));
const storyboard = ui.shotStoryboard(coordinationAction, coordinationPlan, storyboardFrames);
assert.deepEqual(storyboard.map(stage => stage.title), ["下蹲与持球", "起身与举球", "离手与随挥"]);
assert.equal(storyboard.filter(stage => stage.focus).length, 1);
assert.ok(storyboard.every(stage => stage.frames.length >= 2));
assert.deepEqual(ui.shotStoryboard({ ...coordinationAction, pose_identity_continuity: { status: "UNSTABLE" } }, coordinationPlan, storyboardFrames), []);
assert.equal(ui.shotStoryboard({ ...coordinationAction, release_event_status: "UNVERIFIED_FALLBACK" }, { ...coordinationPlan, status: "POSE_ONLY" }, storyboardFrames).at(-1).title, "手臂伸展与随挥");
assert.equal(ui.shotSessionSummary([{ fingerprint: "a" }]), null);
const session = ui.shotSessionSummary([
  { fingerprint: "a", setup: "mid|right|side", code: "early_ball_set", title: "举球早" },
  { fingerprint: "b", setup: "mid|right|side", code: "early_ball_set", title: "举球早" },
  { fingerprint: "c", setup: "far|right|side", code: "late_release", title: "离手晚" },
  { fingerprint: "b", setup: "mid|right|side", code: "early_ball_set", title: "举球早" },
]);
assert.equal(session.records.length, 3);
assert.equal(session.comparableCount, 2);
assert.deepEqual(session.repeated, [{ title: "举球早", count: 2 }]);
const heldTimelineAction = {
  ...coordinationAction,
  timing_quality: {
    status: "WITHHELD",
    supports_physical_timing: false,
    evidence: { start_frame: 35, end_frame: 53 },
  },
  knee_to_elbow_peak_ms: null,
  peak_knee_extension: { frame_index: 38, relative_to_release_ms: null },
  peak_elbow_extension: { frame_index: 43, relative_to_release_ms: null },
  pre_release_motion_pause: { status: "WITHHELD", reason: "untrusted_video_cadence" },
};
const heldTimelinePlan = ui.coordinationV2Plan(heldTimelineAction);
assert.equal(heldTimelinePlan.status, "CONTEXT_ONLY");
assert.equal(heldTimelinePlan.primary.code, "timing_context");
assert.match(heldTimelinePlan.headline, /时间轴/);
assert.doesNotMatch(heldTimelinePlan.primary.detail, /\d+ ms/);
assert.match(ui.coachingSummary(heldTimelineAction).observation, /不换算毫秒/);
assert.equal(ui.coachingChecklist(heldTimelineAction)[0].title, "视频时间轴");
const untrustedTimingShareable = ui.shareableReportData({
  timing_quality: { status: "WITHHELD", supports_physical_timing: false },
  action_sequence: { status: "AVAILABLE", release_frame: 44, timing_quality: { supports_physical_timing: false } },
  p_eye: { qualification: { status: "AVAILABLE" } },
  ball_trajectory_quality: { flight_trajectory_ready: true },
  release_measurement: { release_state: { qualification: "HIGH" } },
}, heldTimelinePlan, "held.mp4");
assert.equal(untrustedTimingShareable.evidence.releaseConfirmed, true);
assert.equal(untrustedTimingShareable.evidence.physicalMeasurementQualified, false);
const coordinationWithSubstantialDrift = ui.coordinationV2Plan({
  ...coordinationAction,
  camera_motion: { status: "STABLE" },
  pose_view_context: { status: "SIDE_OR_FRONT" },
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  late_ball_lift_sequence: { status: "OBSERVED" },
  post_release_lateral_drift: { status: "FLAGGED", body_heights: 0.61, start_frame: 44, end_frame: 59 },
});
assert.equal(coordinationWithSubstantialDrift.status, "PILOT_FINDING");
assert.equal(coordinationWithSubstantialDrift.primary.code, "post_release_drift");
assert.match(coordinationWithSubstantialDrift.primary.impact, /有意向前跳/);
const singleShotPathCurve = ui.coordinationV2Plan({
  ...coordinationAction,
  pre_release_ball_path: { status: "FLAGGED", start_frame: 18, end_frame: 44, furthest_frame: 31, cross_track_deviation_body_heights: 0.13 },
});
assert.equal(singleShotPathCurve.supportingResults.some((item) => item.code === "ball_path_detour"), false);
assert.equal(singleShotPathCurve.supportingResults.filter((item) => item.state === "observed" && item.code === "coordination_checks").length, 1);
const coordinationCopy = ui.playerReport({ primary: { code: "maintain" }, supportingResults: [{ code: "coordination_checks", state: "observed", title: "举球后没有明显回落；起身到出手没有明显停顿", detail: "球举起来后，没有明显再跟着身体落下去。 起身到出手，没有看到身体和投篮臂一起停住。" }] });
const unclearBallPlan = { primary: { code: "coordination_early_hand_set" }, supportingResults: [{ state: "withheld", title: "举球和下蹲是否连贯", detail: "这段动作还没看清，补全对应画面后再判断。" }, { state: "withheld", title: "举球有没有跟上起身", detail: "这段动作还没看清，补全对应画面后再判断。" }] };
const unclearBallBefore = JSON.stringify(unclearBallPlan), unclearBallCopy = ui.playerReport(unclearBallPlan);
assert.equal(unclearBallCopy.supporting[0].title, "篮球上举后，有没有再次回落");
assert.match(unclearBallCopy.supporting[0].detail, /准备到出手的篮球位置/);
assert.match(unclearBallCopy.supporting[1].detail, /身体起身和篮球上举/);
assert.equal(JSON.stringify(unclearBallPlan), unclearBallBefore);
assert.match(ui.supportingSummary(unclearBallPlan), /准备到出手的篮球位置/);
assert.equal(ui.shareableReportData({}, unclearBallPlan).secondaryFindings[0].title, unclearBallCopy.supporting[0].title);
assert.equal(coordinationCopy.supporting[0].title, "举球、起身和出手的衔接");
assert.equal(coordinationCopy.supporting[0].detail.split("\n").length, 2);
assert.match(coordinationCopy.supporting[0].detail, /没有明显再跟着身体落下去/);
const unconfirmedCoordination = ui.coordinationV2Plan(coordinationAction, false);
assert.equal(unconfirmedCoordination.status, "WITHHELD");
assert.equal(unconfirmedCoordination.primary, null);
assert.match(unconfirmedCoordination.headline, /还没看清/);
const unclearShooterPlan = ui.coordinationV2Plan({ status: "WITHHELD", reason: "释放帧附近有多名球员，且没有唯一明显的投篮姿态" }, false);
assert.equal(unclearShooterPlan.headline, "出手时没能认准正在投篮的人");
assert.doesNotMatch(ui.playerReport(unclearShooterPlan).observation, /身体姿态只有|系统|身份/);
assert.equal(coordinationPlan.version, "coordination_v2.0");
assert.equal(coordinationPlan.primary.code, "coordination_ball_reversal");
assert.equal(coordinationPlan.primary.rule.id, "CHAIN-03");
assert.equal(coordinationPlan.comparison.changed, false);
assert.match(coordinationPlan.primary.detail, /举起又回落/);
assert.ok(coordinationPlan.supportingResults.some((item) => item.state === "observed" && /随挥/.test(item.title)));
assert.ok(coordinationPlan.supportingResults.some((item) => item.state === "withheld" && /举手和下蹲/.test(item.title)));
const coordinationWithArmDrop = ui.coordinationV2Plan({
  ...coordinationAction,
  shooting_side_reliability: { status: "SUPPORTED" },
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  late_ball_lift_sequence: { status: "OBSERVED" },
  follow_through_arm_evidence: { wrist_above_shoulder_fraction: 0.3 },
});
assert.equal(coordinationWithArmDrop.primary.code, "early_arm_drop", "A visible arm observation must not be hidden behind a no-supported-issue headline");
assert.equal(coordinationWithArmDrop.status, "SINGLE_OBSERVATION");
assert.match(ui.playerReport(coordinationWithArmDrop).title, /肩膀以下/);
assert.match(ui.playerReport(coordinationWithArmDrop).tip, /命中的影响.*需要多次试投/);
assert.ok(ui.playerReport(coordinationWithArmDrop).references.some(source => source.id === "N146"));
assert.ok(coordinationWithArmDrop.primary.endFrame >= coordinationWithArmDrop.primary.startFrame);
const weakArmIdentity = ui.coordinationV2Plan({ ...coordinationAction,
  ball_loading_sequence: { status: "OBSERVED" }, early_hand_set_sequence: { status: "OBSERVED" }, late_ball_lift_sequence: { status: "OBSERVED" },
  shooting_side_reliability: { status: "WITHHELD" }, follow_through_arm_evidence: { wrist_above_shoulder_fraction: 0.3 },
});
assert.notEqual(weakArmIdentity.primary.code, "early_arm_drop");
const isolatedElbowObservation = ui.coordinationV2Plan({ ...coordinationAction,
  ball_loading_sequence: { status: "OBSERVED" }, early_hand_set_sequence: { status: "OBSERVED" }, late_ball_lift_sequence: { status: "OBSERVED" },
  pose_view_context: { status: "SIDE_OR_FRONT" }, shooting_side_reliability: { status: "SUPPORTED" },
  post_release_elbow_extension: { status: "FLAGGED", release_angle_deg: 142, continued_extension_deg: 5, max_extension_frame: 48 },
});
assert.equal(isolatedElbowObservation.primary.code, "incomplete_arm_extension");
assert.equal(isolatedElbowObservation.status, "SINGLE_OBSERVATION");
assert.match(ui.playerReport(isolatedElbowObservation).tip, /肘角没有统一标准/);
assert.notEqual(ui.coordinationV2Plan({ ...coordinationAction,
  shooting_side_reliability: { status: "SUPPORTED" }, follow_through_arm_evidence: { wrist_above_shoulder_fraction: .3 },
}).primary.code, "early_arm_drop", "A directly evidenced earlier coordination event keeps priority");
const limitedProjectionPlan = ui.coordinationV2Plan({
  ...coordinationAction,
  pose_view_context: { status: "OBLIQUE_OR_UNCERTAIN" },
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  late_ball_lift_sequence: { status: "OBSERVED" },
  loading_to_release_motion: { knee_extension_deg: 30 },
  knee_to_elbow_peak_ms: 167,
});
assert.ok(!limitedProjectionPlan.supportingResults.some((item) => item.code === "chain_timing"));
assert.ok(limitedProjectionPlan.supportingResults.some((item) => item.code === "follow_through_hold"));
const visibleTorsoAction={...coordinationAction,ball_loading_sequence:{status:"OBSERVED"},
  early_hand_set_sequence:{status:"OBSERVED"},deepest_knee_bend:{frame_index:36},
  series:Array.from({length:23},(_,i)=>({frame_index:14+i,torso_lean_deg:5+i*.8}))};
for(const ballOrder of [{status:"OBSERVED"},null]){
  const observed=ui.coordinationV2Plan({...visibleTorsoAction,ball_loading_sequence:ballOrder});
  assert.equal(observed.status,"SINGLE_OBSERVATION");
  assert.equal(observed.primary.code,"loading_torso_lean");
  assert.equal(ui.coachPresentation(observed).tone,"neutral");
  assert.match(observed.impact,/倾斜幅度.*前后方向/);
  assert.match(observed.drill,/保持原动作/);
  assert.ok(ui.playerReport(observed).references.length);
  assert.equal(ui.conditionalInference(observed),null);
}
const savedTorsoPlan={available:true,status:"SINGLE_OBSERVATION",headline:"下蹲时，上身比准备时更斜",primary:{code:"loading_torso_lean",ruleId:"BAL-03",startFrame:5,endFrame:22,frameIndex:22,
  detail:"第 6～23 帧，上身与竖直方向的夹角增加约 12°。二维画面不能单独判断这是向前还是向后，因此这次只作为提醒。"}};
const savedTorsoBefore=JSON.stringify(savedTorsoPlan),plainTorso=ui.playerReport(savedTorsoPlan);
assert.equal(plainTorso.observation,"第 6～23 帧，下蹲时，上身比准备时多倾斜了约 12°。");
assert.match(plainTorso.explanation,/倾斜幅度.*前后方向/);
assert.match(plainTorso.cue,/保持原动作/);
assert.match(plainTorso.tip,/下蹲前后.*前倾还是后仰.*分不清.*没有统一/);
assert.match(plainTorso.practice,/保持原动作/);
assert.doesNotMatch(plainTorso.observation+plainTorso.explanation+plainTorso.cue,/不是|不等于|但这|而是/);
assert.doesNotMatch(JSON.stringify(plainTorso),/只作为提醒/);
assert.equal(JSON.stringify(savedTorsoPlan),savedTorsoBefore,"Display rewriting must not mutate stored facts or frame windows");
assert.ok(!plainTorso.references.some(source=>source.id==="A01"),"Shoulder/elbow coordination is not specific evidence for the torso observation");
assert.match(plainTorso.references.find(source=>source.id==="N03").relevance,/罚球离手.*跳投下蹲/);
assert.match(ui.referenceSummary(savedTorsoPlan),/调整.*下蹲.*依据还不充分/);
assert.match(ui.referenceSummary(savedTorsoPlan),/这些资料能解释什么/);
const supportingTorso=ui.playerReport({primary:{code:"coordination_continuous"},supportingResults:[savedTorsoPlan.primary]}).supporting[0];
assert.equal(supportingTorso.detail,plainTorso.observation);
assert.match(supportingTorso.tip,/保留原动作.*前倾还是后仰/);
const exportedTorso=ui.shareableReportData({}, {available:true,primary:{code:"coordination_continuous"},reviews:[savedTorsoPlan.primary]});
assert.equal(exportedTorso.secondaryFindings[0].observation,plainTorso.observation);
assert.equal(exportedTorso.secondaryFindings[0].tip,supportingTorso.tip);
const savedCoachCopy=ui.playerReport({status:"NO_SUPPORTED_ISSUE",primary:{code:"coach_no_supported_issue"},coachAgent:{applied:true,status:"NO_SUPPORTED_ISSUE"},impact:"这些数字只说明本次可测的先后顺序没有明显断开，不代表已经确认练习类型或腿部发力方式，也不能说明命中原因或长期习惯。"});
const noIssueExtraCue = ui.playerReport({ status: "NO_SUPPORTED_ISSUE", primary: { code: "coach_no_supported_issue", detail: "起身到出手没有明显停顿。" }, coachAgent: { applied: true, status: "NO_SUPPORTED_ISSUE" }, drill: "留意手腕是否自然放松。", impact: "这球衔接连贯，下一球可以留意手腕是否自然放松。" });
assert.equal(noIssueExtraCue.cue, "保持现在的出手节奏。");
assert.equal(noIssueExtraCue.explanation, "先保留这次的节奏，再看看接下来几球是否同样顺手。");
assert.equal(noIssueExtraCue.observation, "起身到出手没有明显停顿。");
assert.match(savedCoachCopy.explanation,/保留这次的节奏.*接下来几球/);
assert.match(savedCoachCopy.tip,/同距离.*起身/);
assert.notEqual(ui.coordinationV2Plan({...visibleTorsoAction,pose_view_context:{status:"OBLIQUE_OR_UNCERTAIN"}}).status,"SINGLE_OBSERVATION");
assert.equal(ui.coordinationV2Plan({...visibleTorsoAction,ball_loading_sequence:coordinationAction.ball_loading_sequence}).primary.code,"coordination_ball_reversal");
assert.equal(ui.coordinationV2Plan(visibleTorsoAction,false).status,"WITHHELD");
assert.notEqual(ui.coordinationV2Plan({ ...coordinationAction,
  ball_loading_sequence: { ...coordinationAction.ball_loading_sequence,
    early_lift: { start_frame: 24, end_frame: 18, body_heights: 0.13 } },
}).primary?.code, "coordination_ball_reversal");
const coachEvidence = ui.buildCoachEvidencePackage({
  metadata: { fps: 30 },
  p_eye: { qualification: { status: "AVAILABLE" } },
  release_fusion: { final_source: "p_eye_recovery_v3_strict_release" },
  ball_trajectory_quality: { flight_trajectory_ready: true },
  analysis_provenance: { source_fingerprint: "abc123", coordination_analysis_version: "coordination_v2.0" },
}, coordinationAction, coordinationPlan, { shot_distance: "THREE_POINT", concern: "RANGE" });
assert.equal(coachEvidence.schema_version, "p-shot-coach-evidence-1");
assert.deepEqual(coachEvidence.user_context, {
  shot_distance: { code: "THREE_POINT", label: "三分" },
  concern: { code: "RANGE", label: "投不远 / 感觉费力" },
});
assert.deepEqual(ui.normalizeUserContext(coachEvidence.user_context), coachEvidence.user_context);
assert.deepEqual(ui.normalizeUserContext(), {
  shot_distance: { code: "UNKNOWN", label: "不确定" },
  concern: { code: "UNSPECIFIED", label: "还没说明" },
});
assert.equal(ui.userContextSummary(), "距离不确定 · 先看整体动作");
assert.equal(ui.userContextSummary(coachEvidence.user_context), "三分 · 投不远 / 感觉费力");
assert.match(ui.userContextGuidance({ concern: "CONSISTENCY" }), /多次投篮/);
assert.match(ui.userContextGuidance({ concern: "RANGE" }), /同距离.*费力/);
assert.match(ui.userContextGuidance({ concern: "CHECK_ONLY" }), /动作顺手.*继续保持/);
assert.deepEqual(coachEvidence.media_evidence, []);
assert.ok(coachEvidence.facts.some((fact) => fact.id === "ball_loading_sequence"));
assert.deepEqual(coachEvidence.eligible_findings[0].evidence_refs, ["ball_loading_sequence", "release_event"]);
const heldEvidence = ui.buildCoachEvidencePackage({ metadata: { fps: 30 } }, heldTimelineAction, heldTimelinePlan);
assert.ok(!heldEvidence.facts.some((fact) => fact.id === "knee_elbow_peak_gap"));
assert.equal(heldEvidence.facts.find((fact) => fact.id === "capture_context").value.timing_status, "WITHHELD");
const agentPlan = ui.applyCoachDecision(coordinationPlan, {
  status: "APPLIED", provider: "deepseek", model: "deepseek-flash",
  decision: {
    status: "USE_CANDIDATE", selected_code: "coordination_ball_reversal",
    title: "下沉和抬球分成了两段",
    observation: "本次球先抬高，身体继续下沉后才重新向上。",
    interpretation: "这次能确认方向发生变化，但不推断命中影响。",
    cue: "下一球先完成下沉，再让球连续向上。",
    evidence_refs: ["ball_loading_sequence", "release_event"],
  },
});
assert.equal(agentPlan.primary.code, "coordination_ball_reversal");
assert.equal(agentPlan.primary.startFrame, coordinationPlan.primary.startFrame);
assert.equal(agentPlan.primary.rule.id, "CHAIN-03");
assert.equal(agentPlan.drill, "下一球先完成下沉，再让球连续向上。");
assert.equal(agentPlan.coachAgent.applied, true);
assert.equal(ui.applyCoachDecision(coordinationPlan, {
  status: "APPLIED", decision: { status: "USE_CANDIDATE", selected_code: "invented_problem" },
}), coordinationPlan);
const agentNoIssue = ui.applyCoachDecision(coordinationPlan, {
  status: "APPLIED", provider: "deepseek", model: "deepseek-flash",
  decision: {
    status: "NO_SUPPORTED_ISSUE", selected_code: null,
    title: "本次没有证据充分的主要问题",
    observation: "当前证据不足以支持候选问题。",
    interpretation: "这不代表所有动作细节都已经验证。",
    cue: "下一球保持当前节奏。",
    evidence_refs: ["release_event"],
  },
});
assert.equal(agentNoIssue.status, "NO_SUPPORTED_ISSUE");
assert.equal(agentNoIssue.primary.focusCode, "maintain");
assert.equal(agentNoIssue.primary.rule, null);
assert.ok(ui.coachPresentation(coordinationPlan).headline.includes("没有连成"));
assert.ok(ui.coachPresentation(coordinationPlan).cue.includes("连续向上"));
assert.equal(ui.coachPresentation(coordinationPlan).tone, "finding");
assert.equal(ui.coachPresentation(agentNoIssue).tone, "positive");
assert.match(ui.coachPresentation(agentNoIssue).scope, /手指触球/);
assert.equal(ui.coachPresentation(unconfirmedCoordination).scope, "动作好坏、原因和具体改法");

const pausedCoordination = ui.coordinationV2Plan({
  ...coordinationAction,
  release_epoch_frames: [42,44],
  ball_loading_sequence: null,
  deepest_knee_bend: { frame_index: 34, angle_deg: 130 },
  series: [
    { frame_index: 34, pelvis_y_px: 200, knee_angle_deg: 130, body_height_px: 100 },
    { frame_index: 37, pelvis_y_px: 191, knee_angle_deg: 142, body_height_px: 100 },
  ],
  pre_release_motion_pause: { status: "FLAGGED", start_frame: 37, end_frame: 41, duration_ms: 133 },
});
assert.equal(pausedCoordination.primary.code, "coordination_pause");
assert.match(pausedCoordination.primary.detail,/第 43～45 帧/);
assert.doesNotMatch(pausedCoordination.primary.detail,/第 45 帧离手/);
assert.equal(pausedCoordination.primary.rule.id, "TEMPO-01");
const preparationPause = ui.coordinationV2Plan({
  ...pausedCoordination,
  status: "AVAILABLE",
  release_frame: 44,
  ball_loading_sequence: null,
  early_hand_set_sequence: null,
  deepest_knee_bend: { frame_index: 13, angle_deg: 175 },
  series: [
    { frame_index: 13, pelvis_y_px: 200, knee_angle_deg: 175, body_height_px: 100 },
    { frame_index: 16, pelvis_y_px: 200, knee_angle_deg: 175, body_height_px: 100 },
  ],
  pre_release_motion_pause: { status: "FLAGGED", start_frame: 13, end_frame: 16, duration_ms: 120 },
});
assert.notEqual(preparationPause.primary.code, "coordination_pause");

const earlyHandSetCoordination = ui.coordinationV2Plan({
  ...coordinationAction,
  ball_loading_sequence: null,
  early_hand_set_sequence: {
    status: "FLAGGED",
    high_set_start_frame: 15,
    high_set_end_frame: 17,
    continued_loading_end_frame: 31,
    knee_bend_deg: 33,
  },
});
assert.equal(earlyHandSetCoordination.primary.code, "coordination_early_hand_set");
assert.equal(earlyHandSetCoordination.primary.rule.id, "CHAIN-03");
assert.match(earlyHandSetCoordination.primary.detail, /继续弯曲约 33°/);
assert.doesNotMatch(earlyHandSetCoordination.primary.impact, /篮球身份不连续/);
const combinedEarlySetCoordination = ui.coordinationV2Plan({
  ...coordinationAction,
  early_hand_set_sequence: {
    status: "FLAGGED",
    high_set_start_frame: 15,
    high_set_end_frame: 17,
    continued_loading_end_frame: 31,
    knee_bend_deg: 33,
  },
});
assert.equal(combinedEarlySetCoordination.primary.code, "coordination_early_hand_set");

const incompleteCoordination = ui.coordinationV2Plan({
  ...coordinationAction,
  ball_loading_sequence: null,
  early_hand_set_sequence: null,
});
assert.equal(incompleteCoordination.status, "PARTIAL_EVIDENCE");
assert.equal(incompleteCoordination.primary.code, "coordination_evidence_incomplete");
const withheldLateBall = ui.coordinationV2Plan({
  ...coordinationAction,
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  late_ball_lift_sequence: { status: "WITHHELD" },
});
assert.equal(withheldLateBall.status, "PARTIAL_EVIDENCE");
const uncertainArmPlan = ui.coordinationV2Plan({ ...coordinationAction, ...ambiguousShootingArm });
assert.equal(uncertainArmPlan.supportingResults.some(item => item.code === "incomplete_arm_extension"), false);
assert.equal(uncertainArmPlan.supportingResults.find(item => item.code === "shooting_arm_uncertain").state, "withheld");
assert.match(uncertainArmPlan.supportingResults.find(item => item.code === "shooting_arm_uncertain").detail, /没分清投篮手和辅助手/);
const alreadyLoweredAtClipStart = ui.coordinationV2Plan({
  ...coordinationAction,
  release_frame: 28,
  phases: [{ key: "loading", start_frame: 0, end_frame: 0 }],
  coordination_v2: { phases: [{ key: "loading", start_frame: 0, end_frame: 0 }] },
  deepest_knee_bend: { frame_index: 0, angle_deg: 172 },
  ball_loading_sequence: null,
  early_hand_set_sequence: null,
  late_ball_lift_sequence: { status: "OBSERVED" },
  series: Array.from({ length: 29 }, (_, frame_index) => ({ frame_index, ball_y_px: 290 - frame_index })),
});
assert.equal(alreadyLoweredAtClipStart.status, "PARTIAL_EVIDENCE");
assert.match(alreadyLoweredAtClipStart.primary.title, /没拍到可比较的下沉段/);
assert.match(alreadyLoweredAtClipStart.primary.detail, /能跟到篮球/);
assert.doesNotMatch(alreadyLoweredAtClipStart.primary.detail, /没有足够的篮球位置/);
const littleKneeLoading = ui.coordinationV2Plan({
  ...coordinationAction,
  phases: [{ key: "loading", start_frame: 13, end_frame: 43 }],
  coordination_v2: { phases: [{ key: "loading", start_frame: 13, end_frame: 43 }] },
  release_frame: 43,
  deepest_knee_bend: { frame_index: 43, angle_deg: 176 },
  loading_to_release_motion: { knee_extension_deg: 0 },
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  late_ball_lift_sequence: null,
  series: Array.from({ length: 31 }, (_, offset) => ({ frame_index: 13 + offset, ball_y_px: 290 - offset })),
});
assert.equal(littleKneeLoading.status, "PARTIAL_EVIDENCE");
assert.match(littleKneeLoading.primary.title, /腿部变化太小/);
assert.doesNotMatch(littleKneeLoading.primary.detail, /没有足够的篮球位置/);

const peakGapOnly = ui.coordinationV2Plan({
  ...coordinationAction,
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  peak_knee_extension: { frame_index: 28, relative_to_release_ms: -360 },
  peak_elbow_extension: { frame_index: 35, relative_to_release_ms: -80 },
  coordination_v2: {
    ...coordinationAction.coordination_v2,
    qualification: { shooting_side: { status: "SUPPORTED" } },
  },
});
assert.equal(peakGapOnly.status, "NO_SUPPORTED_ISSUE");
assert.equal(peakGapOnly.primary.code, "coordination_continuous");
assert.ok(peakGapOnly.primary.detail.includes("练习类型和腿部怎样发力，还需要另外了解"));
assert.match(peakGapOnly.primary.impact, /手指触球.*拨腕.*旋转.*还看不清/);
assert.ok(!peakGapOnly.drill.includes("下沉—起身"));
const neutralStanceWording = ui.coordinationV2Plan({
  ...coordinationAction,
  ball_loading_sequence: { status: "OBSERVED" },
  early_hand_set_sequence: { status: "OBSERVED" },
  coordination_v2: {
    ...coordinationAction.coordination_v2,
    qualification: { shooting_side: { status: "SUPPORTED" } },
    metrics: { stance_width: { status: "OBSERVED_2D_PROXY" } },
  },
});
assert.equal(neutralStanceWording.status, "NO_SUPPORTED_ISSUE");
assert.ok(neutralStanceWording.observedMetrics.includes("双脚间画面距离"));
assert.doesNotMatch(neutralStanceWording.primary.detail, /站姿/);
const handOrderOnly = ui.coordinationV2Plan({
  ...coordinationAction,
  ball_loading_sequence: null,
  early_hand_set_sequence: { status: "OBSERVED" },
  late_ball_lift_sequence: null,
});
assert.equal(handOrderOnly.status, "PARTIAL_EVIDENCE");
assert.equal(handOrderOnly.primary.code, "coordination_evidence_incomplete");
assert.deepEqual(movingEvidence.events, ["collection", "release"]);
assert.ok(movingEvidence.joints.includes(10));
assert.ok(movingEvidence.joints.includes(16));
assert.equal(ui.evidenceSpec("rear_view_context", "right").title, "背身出手与篮球路线");
assert.equal(ui.evidenceSpec("front_view_context", "right").title, "正面出手与篮球路线");
assert.equal(ui.evidenceSpec("pre_release_pause", "right").title, "停顿与重新启动");
assert.equal(ui.evidenceSpec("late_ball_lift", "right").title, "身体与篮球的上升顺序");
assert.equal(ui.evidenceSpec("incomplete_arm_extension", "right").title, "离手后的投篮臂伸展");
assert.equal(ui.evidenceSpec("post_release_drift", "right").title, "离手后的身体移动");
assert.equal(ui.evidenceSpec("ball_path_detour", "right").title, "抬球路径");

const visibleInference = ui.conditionalInference({
  status: "PILOT_FINDING",
  impact: "可能与力量传导不足有关。",
});
const independentPreparation = {
  status: "AVAILABLE", release_frame: 45, release_event_status: "UNVERIFIED_FALLBACK",
  subject_height_frame_fraction: .6, deepest_knee_bend: { frame_index: 40 },
  series: Array.from({ length: 20 }, (_, i) => ({ frame_index: 30 + i, knee_angle_deg: 120, torso_lean_deg: 1 })),
  high_hand_preparation: { status: "OBSERVED", start_frame: 38, end_frame: 49, extension_frame: 52 },
};
const preparationPlan = ui.coordinationV2Plan(independentPreparation, false);
assert.equal(preparationPlan.status, "POSE_ONLY");
assert.equal(preparationPlan.primary.code, "high_hand_preparation");
assert.ok(ui.playerReport(preparationPlan).references.length >= 1);
assert.match(preparationPlan.primary.detail, /球什么时候离手.*还没看清/);
assert.equal(ui.releaseFrameRange(independentPreparation), "未确认");
assert.equal(ui.evidenceSpec("high_hand_preparation").ball, false);
assert.equal(ui.coordinationV2Plan({ ...independentPreparation, subject_height_frame_fraction: .1 }, false).available, false);
assert.equal(ui.coordinationV2Plan({ ...independentPreparation, pose_identity_continuity: { status: "UNSTABLE" } }, false).available, false);
const bodyPose = (frame, kneeAngle, handsHigh) => {
  const points = Array.from({ length: 17 }, () => [0, 0]);
  const radians = kneeAngle * Math.PI / 180;
  for (const [shoulder, wrist, hip, knee, ankle, x] of [[5, 9, 11, 13, 15, 0], [6, 10, 12, 14, 16, 2]]) {
    points[shoulder] = [x, -1]; points[wrist] = [x, handsHigh ? -2 : 0];
    points[hip] = [x, 0]; points[knee] = [x, 1];
    points[ankle] = [x + Math.sin(radians), 1 - Math.cos(radians)];
  }
  return { frame_index: frame, pose: { person_count: 1, keypoints: points, confidence: Array(17).fill(.9) } };
};
const bodySequence = Array.from({ length: 20 }, (_, frame) =>
  bodyPose(frame, frame < 8 ? 160 - frame * 5 : 125 + (frame - 8) * 4, frame >= 12));
const bodyPlan = ui.coordinationV2Plan({ ...independentPreparation,
  high_hand_preparation: null, pose_track: bodySequence }, false);
assert.equal(bodyPlan.status, "POSE_ONLY");
assert.equal(bodyPlan.primary.code, "pose_only_body_sequence");
assert.match(bodyPlan.headline, /先屈膝/);
assert.match(bodyPlan.primary.detail, /第 8 帧.*第 13 帧/);
assert.doesNotMatch(bodyPlan.primary.detail, /出手角度.*°/);
assert.match(ui.playerReport(bodyPlan).practice, /屈膝与双手抬到肩膀上方的先后及节奏/);
assert.doesNotMatch(ui.playerReport(bodyPlan).practice, /上身怎样变化/);
const bodyReport = { action_sequence: { ...independentPreparation, high_hand_preparation: null,
  phases: [{ key: "follow_through", start_frame: 16, end_frame: 19 }] },
  p_eye: { pose_track: bodySequence },
  frames: [{ key: "setup", frame_index: 14, dataUrl: "wrong-setup" },
    { key: "dip", frame_index: 16, dataUrl: "wrong-dip" }],
  dense_ball_observations: { frames: bodySequence.map((item) => ({
    frame_index: item.frame_index, timestamp: item.frame_index / 30,
    image_data_url: `body-${item.frame_index}`, pose: item.pose })) } };
const bodyMoments = ui.actionKeyframes(bodyReport);
assert.deepEqual(bodyMoments.map((item) => [item.label, item.frame_index]),
  [["片段开头", 0], ["膝盖最弯", 7], ["双手举过肩", 12]]);
assert.equal(ui.shotStoryboard({ ...bodyReport.action_sequence, pose_track: bodySequence }, bodyPlan,
  bodyReport.dense_ball_observations.frames)[0].title, "屈膝与举手");
assert.equal(ui.coordinationV2Plan({ ...independentPreparation, high_hand_preparation: null,
  pose_track: bodySequence.filter((item) => item.frame_index !== 12) }, false).primary.code,
  "pose_only_observation", "A missing frame at hand lift must not imply a continuous gesture");
assert.equal(ui.coordinationV2Plan({ ...independentPreparation,
  high_hand_preparation: null, pose_track: bodySequence.map((item) => ({ ...item,
    pose: { ...item.pose, identity_break: true } })) }, false).primary.code, "pose_only_observation");
assert.match(visibleInference.text, /力量传导不足/);
assert.match(visibleInference.note, /具体原因还需要试投验证/);
assert.equal(ui.conditionalInference({ status: "NO_SUPPORTED_ISSUE", impact: "保持当前动作。" }), null);
assert.equal(ui.conditionalInference({ status: "PARTIAL_EVIDENCE", impact: "证据不足。" }), null);

const evidencePoints = Array.from({ length: 17 }, (_, index) => ({ x: index * 10, y: index * 6, confidence: 1 }));
const focusedCrop = ui.evidenceCrop([{ pose: { keypoints: evidencePoints } }], armEvidence);
assert.ok(focusedCrop.width > 0 && focusedCrop.height > 0);
assert.ok(Math.abs(focusedCrop.width / focusedCrop.height - 1.6) < 0.001);
assert.equal(ui.evidenceCrop([], armEvidence), null);

console.log("P-UI-V2 UI model checks: PASS");

const plainEarlySet = ui.playerReport(combinedEarlySetCoordination);
assert.equal(plainEarlySet.title, "手举高后，身体还在下蹲");
assert.doesNotMatch(plainEarlySet.observation, /帧|°|反向重启/);
assert.match(plainEarlySet.evidence, /继续弯曲约 33°/);
assert.match(plainEarlySet.explanation, /可能/);
assert.ok(plainEarlySet.supporting.some(item => item.code === "coordination_ball_reversal"));
assert.equal(plainEarlySet.evidenceParts.length, 2);
assert.equal(ui.releaseFrameRange({ status: "AVAILABLE", release_epoch_frames: [67, 69] }), "第 68～70 帧");
assert.equal(ui.releaseFrameRange({ status: "WITHHELD", release_epoch_frames: [67, 69] }), "未确认");
assert.equal(ui.releaseFrameRange({ status: "AVAILABLE", release_frame: 69, release_event_status: "UNVERIFIED_FALLBACK" }), "未确认");
assert.equal(ui.releaseFrameRange({ status: "AVAILABLE", release_frame: 41, release_event_status: "RECOVERED_STRICT_LOCAL_FLIGHT" }, false), "未确认");
assert.equal(ui.actionKeyframes({ p_eye: { status: "WITHHELD" }, action_sequence: { status: "AVAILABLE", release_frame: 41, release_event_status: "RECOVERED_STRICT_LOCAL_FLIGHT" }, frames: [{ key: "release", frame_index: 41, dataUrl: "not-qualified" }] }).some(frame => frame.key === "release"), false);
assert.equal(ui.playerReport(agentNoIssue).title, "这球暂时没有需要优先调整的地方");
const selectedEarlySet = { ...combinedEarlySetCoordination, coachAgent: { applied: true, status: "USE_CANDIDATE" }, impact: "手先到高位、身体再继续下沉，会让最后一段多一次重新对齐；这可能让出手前的动作顺序不够顺。" };
assert.equal(ui.playerReport(selectedEarlySet).explanation, plainEarlySet.explanation);
assert.match(selectedEarlySet.impact, /重新对齐/); // Keep the original decision available in developer data.
const alignedFrames = ui.actionKeyframes({ action_sequence: { status: "AVAILABLE", release_frame: 69, release_epoch_frames: [67, 69], deepest_knee_bend: { frame_index: 61 }, landing_observation: { status: "AVAILABLE", landing_frame: 75 } }, frames: [{ key: "landing", frame_index: 88, dataUrl: "wrong-late-frame" }], dense_ball_observations: { frames: [61, 69, 75].map(frame_index => ({ frame_index, timestamp: frame_index / 30, image_data_url: `source-${frame_index}` })) } });
assert.equal(alignedFrames.find(frame => frame.key === "landing").frame_index, 75);
assert.equal(alignedFrames.find(frame => frame.key === "dip").frame_index, 61);
assert.equal(alignedFrames.find(frame => frame.key === "release").dataUrl, "source-69");
assert.equal(ui.actionKeyframes({ action_sequence: { status: "WITHHELD" }, frames: [{ key: "release" }] }).length, 0);
assert.equal(ui.actionKeyframes({ action_sequence: { status: "WITHHELD" }, frames: [{ key: "landing", label: "落地" }] })[0].label, "动作参考画面 1");
assert.equal(ui.actionKeyframes({ action_sequence: { status: "AVAILABLE", pose_identity_continuity:{status:"UNSTABLE"} }, frames: [{ key:"dip", label:"下沉" }] })[0].label, "动作参考画面 1");
assert.deepEqual(ui.actionKeyframes(null), []);
assert.deepEqual(ui.actionKeyframes({action_sequence:{status:"AVAILABLE",release_frame:39,
  phases:[{key:"follow_through",start_frame:42}],landing_observation:{status:"AVAILABLE",landing_frame:41}},
  dense_ball_observations:{frames:[39,41,42].map(frame_index=>({frame_index,timestamp:frame_index/25,image_data_url:`frame-${frame_index}`}))}
}).map(item=>item.key),["release","landing","follow_through"]);
const scopedStrengths = ui.coachPlan({ status: "AVAILABLE", release_frame: 69, phases: [{ key: "follow_through", start_frame: 72, end_frame: 84 }], follow_through_arm_evidence: { wrist_above_shoulder_fraction: 1 }, landing_observation: { status: "AVAILABLE", classification: "STABLE_IN_VISIBLE_WINDOW", landing_frame: 75, stable_window_end_frame: 81, post_contact_lateral_range_body_heights: 0.01 } }).strengths;
assert.equal(scopedStrengths.find(item => item.code === "follow_through_hold").startFrame, 72);
assert.equal(scopedStrengths.find(item => item.code === "landing_stable").startFrame, 75);
assert.equal(scopedStrengths.find(item => item.code === "landing_stable").endFrame, 81);
const plainChecks = coordinationPlan.supportingResults.find(item => item.code === "coordination_checks");
assert.doesNotMatch(plainChecks.title + plainChecks.detail, /关键时序|逐项核对|反向重启/);
assert.match(plainChecks.title, /没有明显/);

// Display wording may change; observed values and meaningful limits must survive.
for (const code of ["coordination_early_hand_set", "coordination_ball_reversal", "coordination_pause", "coordination_late_ball", "early_arm_drop", "incomplete_arm_extension", "coordination_continuous"]) {
  const copy = ui.playerReport({available:true,status:"PILOT_FINDING",primary:{code,detail:"第 17～25 帧的动作。"}});
  assert.equal(copy.evidence,"第 17～25 帧的动作。");
  assert.doesNotMatch(copy.title+copy.observation+copy.explanation+copy.cue,/不是.*而是|不等于|不代表|逐项核对|当前资格/);
}
const preparedCopy = ui.playerReport(preparationPlan);
assert.equal(preparedCopy.title,"手举高后，膝盖还弯着等了一会儿");
assert.match(preparedCopy.tip,/离手.*没看清.*只能比较手和腿/);
assert.doesNotMatch(preparedCopy.observation,/不把|未确认/);
assert.deepEqual(preparedCopy.evidence.match(/\d+(?:\.\d+)?/g),preparationPlan.primary.detail.match(/\d+(?:\.\d+)?/g));
const savedNormal = ui.playerReport({available:true,status:"NO_SUPPORTED_ISSUE",headline:"本次没有证据充分的主要问题",primary:{code:"coach_no_supported_issue",detail:"第90帧下蹲，第98帧离手。"},coachAgent:{applied:true,status:"NO_SUPPORTED_ISSUE"}});
assert.equal(savedNormal.title,"这球暂时没有需要优先调整的地方");
assert.equal(savedNormal.observation,"第90帧下蹲，第98帧离手。");
assert.match(savedNormal.tip,/同距离.*起身/);
const exportFrames = [39, 45, 53, 61, 69].map(frame_index => ({ frame_index }));
const exportAngle = { startFrame: 39, endFrame: 69, frameIndex: 61 };
assert.deepEqual(ui.angleReportFrames(exportFrames, exportAngle).map(frame => frame.frame_index), [39, 61, 69]);
assert.deepEqual(ui.angleReportFrames([], exportAngle), []);
assert.deepEqual(ui.angleReportFrames([exportFrames[0]], exportAngle), [exportFrames[0]]);
const shortSummary = ui.playerSummary(combinedEarlySetCoordination, {status: "AVAILABLE", release_epoch_frames: [67, 69]}, true, "投篮.mp4", {});
assert.ok(shortSummary.includes(plainEarlySet.cue));
assert.match(shortSummary, /第 68～70 帧/);
assert.doesNotMatch(shortSummary, /原文位置|研究范围/);
