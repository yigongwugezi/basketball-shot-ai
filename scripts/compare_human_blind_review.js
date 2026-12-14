#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const ui = require("../shot-analyzer-prototype/ui-model.js");

const ROOT = path.resolve(__dirname, "..");
const AUDIT = path.join(ROOT, "artifacts", "human_timing_blind_review_20261003");
const REPORT_DIRS = [
  ...(process.argv[2] ? [[path.resolve(process.argv[2]), "current_full_regression"]] : []),
  [path.join(ROOT, "artifacts", "coarse_fix_20261004", "reports"), "coarse_fix_20261004"],
  [path.join(ROOT, "artifacts", "human_timing_pose_identity_8020_recheck_20261004", "reports"), "pose_identity_8020_recheck"],
  [path.join(ROOT, "artifacts", "human_timing_pose_anchor_8020_recheck_20261004", "reports"), "pose_anchor_8020_recheck"],
  [path.join(ROOT, "artifacts", "human_timing_ball_identity_guard_recheck_20261004", "reports"), "ball_identity_guard_recheck"],
  [path.join(ROOT, "artifacts", "human_timing_loading_coverage_recheck_20261004", "reports"), "loading_coverage_recheck"],
  [path.join(ROOT, "artifacts", "human_timing_view_late_recheck_20261004", "reports"), "view_late_recheck"],
  [path.join(ROOT, "artifacts", "human_timing_coverage_recheck_20261004", "reports"), "coverage_recheck"],
  [path.join(ROOT, "artifacts", "human_timing_fresh_20261003", "post_fix_reports"), "post_fix_reanalysis"],
  [path.join(ROOT, "artifacts", "human_timing_fresh_20261003", "reports"), "fresh_full_regression"],
  [path.join(AUDIT, "reanalyzed"), "human_audit_reanalyzed"],
  [path.join(ROOT, "artifacts", "coach_agent_eval_20261003", "reanalyzed"), "reanalyzed"],
  [path.join(ROOT, "artifacts", "pending_product_p_eye_20261001", "reports"), "p_eye"],
  [path.join(ROOT, "artifacts", "pending_product_batch_20260930", "reports"), "baseline"],
];
const ISSUE_CODES = new Set(["coordination_ball_reversal", "coordination_early_hand_set", "coordination_pause", "coordination_late_ball"]);
const HUMAN_WITHHELD_CODES = new Set(["CONTEXT_ONLY", "WITHHELD_VISUAL"]);

function reportFor(stem) {
  for (const [directory, source] of REPORT_DIRS) {
    const file = path.join(directory, `${stem}.json`);
    if (fs.existsSync(file)) {
      try {
        return { report: JSON.parse(fs.readFileSync(file, "utf8")), source };
      } catch {
        continue;
      }
    }
  }
  return null;
}

function systemPlan(report) {
  if ((report.p_eye?.execution_status || report.p_eye?.status) === "ERROR_FALLBACK_TO_LEGACY_EYE") return null;
  const action = report.action_sequence;
  if (!action) return null;
  const confirmed = ui.ballIdentityStatus(report.p_eye) === "CONFIRMED";
  const frames = report.dense_ball_observations?.frames;
  return ui.coordinationV2Plan({
    ...action,
    ball_loading_sequence: confirmed ? ui.detectBallLoadingSequence(action, frames) || action.ball_loading_sequence : action.ball_loading_sequence,
    moving_collection_start_frame: confirmed ? ui.detectMovingShotCollectionStart(action, frames) : null,
    pose_view_context: ui.detectPoseViewContext(action, frames),
  }, confirmed);
}

function evaluate(manifest, human, overrides = {}) {
  const rows = manifest.videos.map(({ file }) => {
    const stem = path.parse(file).name;
    const humanEntry = overrides[stem] || human.labels[stem] || { label: human.default_label, confidence: "MEDIUM" };
    const loaded = reportFor(stem);
    const plan = loaded ? systemPlan(loaded.report) : null;
    const systemCode = plan?.primary?.code || "UNAVAILABLE";
    const humanIssue = ISSUE_CODES.has(humanEntry.label);
    const systemIssue = ISSUE_CODES.has(systemCode);
    const systemConclusiveNoIssue = plan?.status === "NO_SUPPORTED_ISSUE";
    const outcome = HUMAN_WITHHELD_CODES.has(humanEntry.label) ? "HUMAN_WITHHELD"
      : humanIssue && systemCode === humanEntry.label ? "MATCH_ISSUE"
      : !humanIssue && systemConclusiveNoIssue ? "MATCH_NO_ISSUE"
      : !humanIssue && systemIssue ? "FALSE_POSITIVE"
      : humanIssue && !systemIssue && !systemConclusiveNoIssue ? "SAFE_WITHHELD"
      : humanIssue && systemConclusiveNoIssue ? "FALSE_NEGATIVE"
      : !humanIssue && !systemIssue ? "SAFE_WITHHELD"
      : "WRONG_ISSUE";
    return {
      stem,
      human_label: humanEntry.label,
      human_confidence: humanEntry.confidence,
      system_code: systemCode,
      system_status: plan?.status || "UNAVAILABLE",
      report_source: loaded?.source || null,
      outcome,
    };
  });
  const counts = (key) => Object.fromEntries([...rows.reduce((map, row) => map.set(row[key], (map.get(row[key]) || 0) + 1), new Map())]);
  const evaluable = rows.filter((row) => row.outcome !== "HUMAN_WITHHELD");
  const matched = evaluable.filter((row) => row.outcome.startsWith("MATCH_")).length;
  const conclusive = evaluable.filter((row) => row.outcome !== "SAFE_WITHHELD");
  const unsafe = evaluable.filter((row) => ["FALSE_POSITIVE", "FALSE_NEGATIVE", "WRONG_ISSUE"].includes(row.outcome));
  return {
    total: rows.length,
    evaluable: evaluable.length,
    matched,
    exact_agreement: Number((matched / evaluable.length).toFixed(3)),
    conclusive: conclusive.length,
    conclusive_accuracy: Number((matched / Math.max(1, conclusive.length)).toFixed(3)),
    safe_withheld: evaluable.filter((row) => row.outcome === "SAFE_WITHHELD").length,
    unsafe_disagreements: unsafe.length,
    outcomes: counts("outcome"),
    human_labels: counts("human_label"),
    system_codes: counts("system_code"),
    disagreements: rows.filter((row) => !row.outcome.startsWith("MATCH_") && row.outcome !== "HUMAN_WITHHELD"),
    rows,
  };
}

function main() {
  const manifest = JSON.parse(fs.readFileSync(path.join(AUDIT, "manifest.json"), "utf8"));
  const human = JSON.parse(fs.readFileSync(path.join(AUDIT, "human_labels.json"), "utf8"));
  const adjudicationPath = path.join(AUDIT, "adjudication.json");
  const adjudication = fs.existsSync(adjudicationPath)
    ? JSON.parse(fs.readFileSync(adjudicationPath, "utf8")).labels || {}
    : {};
  const output = {
    blind: evaluate(manifest, human),
    adjudicated: evaluate(manifest, human, adjudication),
  };
  const comparisonPath = process.argv[3]
    ? path.resolve(process.argv[3])
    : path.join(AUDIT, "comparison.json");
  fs.mkdirSync(path.dirname(comparisonPath), { recursive: true });
  fs.writeFileSync(comparisonPath, `${JSON.stringify(output, null, 2)}\n`);
  console.log(JSON.stringify({
    blind: { ...output.blind, rows: undefined },
    adjudicated: { ...output.adjudicated, rows: undefined },
  }, null, 2));
}

main();
