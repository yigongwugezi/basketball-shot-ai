#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const ui = require("../shot-analyzer-prototype/ui-model.js");

const ROOT = path.resolve(__dirname, "..");
const MANIFEST = path.join(ROOT, "artifacts", "pending_blind_review_20260930", "manifest.json");
const P_EYE_REPORTS = path.join(ROOT, "artifacts", "pending_product_p_eye_20261001", "reports");
const BASELINE_REPORTS = path.join(ROOT, "artifacts", "pending_product_batch_20260930", "reports");
const OUTPUT = path.join(ROOT, "artifacts", "coach_agent_eval_20261003");
const REANALYZED_REPORTS = path.join(OUTPUT, "reanalyzed");
const ENDPOINT = process.env.COACH_AGENT_URL || "http://127.0.0.1:8020/api/coach";
const ANCHORS = [
  "BV1Bb411P717_P01_C056",
  "BV1Bb411P717_P01_C066",
  "BV1oh4y1Q7RT_P02_C015",
  "BV1b6421M7ER_P01_C025",
];

function stem(file) {
  return path.basename(file, path.extname(file));
}

function sourceGroup(fileStem) {
  return fileStem.replace(/_C\d+$/i, "");
}

function clipNumber(fileStem) {
  return Number(fileStem.match(/_C(\d+)$/i)?.[1] || 0);
}

function selectCases(videos, { stride = 3, maxPerGroup = 12, anchors = ANCHORS } = {}) {
  const unique = new Map(videos.map((video) => [stem(video.file), { ...video, stem: stem(video.file) }]));
  const groups = new Map();
  for (const video of unique.values()) {
    const group = sourceGroup(video.stem);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(video);
  }
  const selected = new Map();
  for (const videosInGroup of groups.values()) {
    videosInGroup.sort((a, b) => clipNumber(a.stem) - clipNumber(b.stem));
    for (const video of videosInGroup.filter((_, index) => index % stride === 0).slice(0, maxPerGroup)) {
      selected.set(video.stem, video);
    }
  }
  for (const anchor of anchors) {
    const video = unique.get(anchor);
    if (video) selected.set(anchor, video);
  }
  return [...selected.values()].sort((a, b) => a.stem.localeCompare(b.stem));
}

function resolveReport(fileStem) {
  const reanalyzed = path.join(REANALYZED_REPORTS, `${fileStem}.json`);
  if (fs.existsSync(reanalyzed)) return { path: reanalyzed, source: "reanalyzed" };
  const pEye = path.join(P_EYE_REPORTS, `${fileStem}.json`);
  if (fs.existsSync(pEye)) return { path: pEye, source: "p_eye" };
  const baseline = path.join(BASELINE_REPORTS, `${fileStem}.json`);
  if (fs.existsSync(baseline)) return { path: baseline, source: "baseline" };
  return null;
}

function buildCase(fileStem, report) {
  if ((report.p_eye?.execution_status || report.p_eye?.status) === "ERROR_FALLBACK_TO_LEGACY_EYE") return { kind: "EYE_ERROR", plan: null, evidence: null };
  const action = report.action_sequence;
  if (!action) return { kind: "NO_ACTION", plan: null, evidence: null };
  const identityConfirmed = ui.ballIdentityStatus(report.p_eye) === "CONFIRMED";
  if (!identityConfirmed) return { kind: "UNCONFIRMED_BALL", plan: null, evidence: null };
  const frames = report.dense_ball_observations?.frames;
  const actionForPlan = {
    ...action,
    ball_loading_sequence: identityConfirmed ? ui.detectBallLoadingSequence(action, frames) || action.ball_loading_sequence : action.ball_loading_sequence,
    moving_collection_start_frame: identityConfirmed ? ui.detectMovingShotCollectionStart(action, frames) : null,
    pose_view_context: ui.detectPoseViewContext(action, frames),
    release_track_consistency: ui.detectReleaseTrackReattachment(action, frames),
  };
  const plan = ui.coordinationV2Plan(actionForPlan);
  const contextOnly = ["moving_shot_context", "rear_view_context"].includes(plan.primary?.code);
  const eligible = plan.available && action.release_event_status !== "UNVERIFIED_FALLBACK" && !contextOnly;
  return {
    kind: eligible ? "AGENT_ELIGIBLE" : contextOnly ? "CONTEXT_ONLY" : plan.available ? "RELEASE_UNVERIFIED" : "UNAVAILABLE",
    action: actionForPlan,
    plan,
    evidence: eligible ? ui.buildCoachEvidencePackage(report, actionForPlan, plan) : null,
    shot_id: fileStem,
  };
}

async function postCoach(evidence) {
  const started = Date.now();
  const response = await fetch(ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(evidence),
    signal: AbortSignal.timeout(120000),
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `HTTP ${response.status}`);
  return { body, latency_ms: Date.now() - started };
}

function summarize(results, selected) {
  const countBy = (values) => Object.fromEntries([...values.reduce((map, value) => map.set(value, (map.get(value) || 0) + 1), new Map())]);
  const agentResults = results.filter((item) => item.agent);
  return {
    created_at: new Date().toISOString(),
    selection: {
      selected: selected.length,
      completed: results.length,
      stride: 3,
      max_per_source_group: 12,
      source_groups: countBy(selected.map((item) => sourceGroup(item.stem))),
      anchors: ANCHORS,
    },
    report_sources: countBy(results.map((item) => item.report_source || "missing")),
    deterministic_kinds: countBy(results.map((item) => item.kind)),
    deterministic_codes: countBy(results.map((item) => item.deterministic_code || "none")),
    agent: {
      called: agentResults.length,
      succeeded: agentResults.filter((item) => item.agent.status === "APPLIED").length,
      failed: agentResults.filter((item) => item.agent.status === "ERROR").length,
      decisions: countBy(agentResults.map((item) => item.agent.decision_status || "ERROR")),
      selected_codes: countBy(agentResults.map((item) => item.agent.selected_code || "none")),
      mean_latency_ms: agentResults.length ? Math.round(agentResults.reduce((sum, item) => sum + (item.agent.latency_ms || 0), 0) / agentResults.length) : 0,
      max_latency_ms: Math.max(0, ...agentResults.map((item) => item.agent.latency_ms || 0)),
    },
  };
}

async function main() {
  const dryRun = process.argv.includes("--dry-run");
  const manifest = JSON.parse(fs.readFileSync(MANIFEST, "utf8"));
  const selected = selectCases(manifest.videos);
  const manifestOut = selected.map((video) => ({
    stem: video.stem,
    file: video.file,
    source_group: sourceGroup(video.stem),
    clip_number: clipNumber(video.stem),
    anchor: ANCHORS.includes(video.stem),
    report: resolveReport(video.stem),
  }));
  fs.mkdirSync(path.join(OUTPUT, "reports"), { recursive: true });
  fs.writeFileSync(path.join(OUTPUT, "manifest.json"), `${JSON.stringify(manifestOut, null, 2)}\n`);
  if (dryRun) {
    console.log(JSON.stringify({ selected: selected.length, groups: new Set(selected.map((item) => sourceGroup(item.stem))).size }, null, 2));
    return;
  }

  let next = 0;
  const results = [];
  async function worker() {
    while (next < manifestOut.length) {
      const index = next++;
      const item = manifestOut[index];
      const outputPath = path.join(OUTPUT, "reports", `${item.stem}.json`);
      if (fs.existsSync(outputPath)) {
        results.push(JSON.parse(fs.readFileSync(outputPath, "utf8")));
        continue;
      }
      let result = { ...item, report_source: item.report?.source || null };
      try {
        if (!item.report) throw new Error("report missing");
        const report = JSON.parse(fs.readFileSync(item.report.path, "utf8"));
        const built = buildCase(item.stem, report);
        result = {
          ...result,
          kind: built.kind,
          deterministic_status: built.plan?.status || null,
          deterministic_code: built.plan?.primary?.code || null,
          eligible_codes: built.evidence?.eligible_findings?.map((candidate) => candidate.code) || [],
        };
        if (built.evidence) {
          try {
            const { body, latency_ms } = await postCoach(built.evidence);
            result.agent = {
              status: body.status,
              provider: body.provider,
              model: body.model,
              latency_ms,
              decision_status: body.decision?.status || null,
              selected_code: body.decision?.selected_code || null,
              title: body.decision?.title || null,
              observation: body.decision?.observation || null,
              interpretation: body.decision?.interpretation || null,
              cue: body.decision?.cue || null,
              evidence_refs: body.decision?.evidence_refs || [],
            };
          } catch (error) {
            result.agent = { status: "ERROR", message: String(error.message || error), latency_ms: 0 };
          }
        }
      } catch (error) {
        result.kind = "ERROR";
        result.error = String(error.message || error);
      }
      fs.writeFileSync(outputPath, `${JSON.stringify(result, null, 2)}\n`);
      results.push(result);
      console.log(`[${results.length}/${manifestOut.length}] ${item.stem} ${result.kind}${result.agent ? ` ${result.agent.decision_status || result.agent.status}` : ""}`);
    }
  }
  await Promise.all(Array.from({ length: 3 }, worker));
  results.sort((a, b) => a.stem.localeCompare(b.stem));
  const summary = summarize(results, selected);
  fs.writeFileSync(path.join(OUTPUT, "summary.json"), `${JSON.stringify(summary, null, 2)}\n`);
  console.log(JSON.stringify(summary, null, 2));
}

module.exports = { stem, sourceGroup, clipNumber, selectCases, buildCase, summarize };
if (require.main === module) main().catch((error) => {
  console.error(error.message || error);
  process.exitCode = 1;
});
