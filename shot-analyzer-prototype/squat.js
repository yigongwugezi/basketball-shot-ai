const $ = (id) => document.getElementById(id);
const SKELETON = [[5,7],[7,9],[6,8],[8,10],[5,6],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
const state = { file: null, objectUrl: null, result: null, timer: null, started: 0, evidencePlaying: false, animationFrame: null, videoFrame: null };

function setService(ok) {
  document.querySelector(".service-state")?.classList.toggle("ready", ok);
  document.querySelector(".service-state")?.classList.toggle("error", !ok);
  $("serviceStatus").textContent = ok ? "分析服务已就绪" : "分析服务未连接";
}
async function checkHealth() { try { setService((await fetch("/api/health")).ok); } catch { setService(false); } }

function chooseFile(file) {
  if (!file) return;
  if (!file.type.startsWith("video/")) return showNotice("请选择视频文件。");
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.file = file; state.objectUrl = URL.createObjectURL(file);
  [$("videoPreview"), $("evidenceVideo")].forEach((video) => { video.src = state.objectUrl; video.load(); });
  document.querySelector(".run-preview").classList.add("has-video");
  $("poseCanvas")?.parentElement.classList.remove("composited");
  $("fileHint").textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(1)} MB`;
  $("analyzeButton").disabled = false; $("resetButton").disabled = false; $("notice").hidden = true;
}

function reset() {
  stopEvidence(); state.file = null; state.result = null;
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl); state.objectUrl = null;
  [$("videoPreview"), $("evidenceVideo")].forEach((video) => { video.pause(); video.removeAttribute("src"); video.load(); });
  document.querySelector(".run-preview").classList.remove("has-video");
  $("poseCanvas")?.parentElement.classList.remove("composited");
  $("videoInput").value = ""; $("fileHint").textContent = "MP4、MOV 等常见格式";
  $("analyzeButton").disabled = true; $("resetButton").disabled = true; $("results").hidden = true; $("notice").hidden = true;
}
function showNotice(message) { $("notice").textContent = message; $("notice").hidden = false; }
function setLoading(active) {
  $("progress").hidden = !active; $("analyzeButton").disabled = active; clearInterval(state.timer);
  if (!active) return;
  state.started = Date.now(); state.timer = setInterval(() => { $("progressTime").textContent = `${Math.floor((Date.now() - state.started) / 1000)} 秒`; }, 1000);
}
async function analyze() {
  if (!state.file) return;
  setLoading(true); $("notice").hidden = true;
  const form = new FormData(); form.append("file", state.file);
  try {
    const response = await fetch("/api/analyze-squat", { method: "POST", body: form });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || "分析失败，请换一段视频再试。");
    state.result = payload; render(payload);
  } catch (error) { showNotice(error.message || "分析失败，请稍后重试。"); }
  finally { setLoading(false); }
}

const metricDefinitions = [
  ["rep_count", "检测到的深蹲", "次", "完整下蹲并重新站起"],
  ["complete_rep_count", "达到判定深度", "次", "最低点同时符合膝角和髋部高度条件的次数"],
  ["completion_rate_pct", "达标比例", "%", "达到判定深度的次数占比"],
  ["bottom_knee_angle_deg_median", "最低点膝盖角度", "°", "所有最低点画面的中间值"],
  ["bottom_hip_relative_knee_pct_median", "最低点髋部高度", "% 身高", "正值表示髋部低于膝盖"],
  ["bottom_trunk_lean_deg_median", "最低点上身前倾", "°", "相对画面竖直方向"],
  ["average_rep_duration_s", "平均每次用时", "秒", "从下降到重新站起"],
  ["tempo_variation_pct", "节奏变化", "%", "越小表示各次用时越接近"],
];

function render(payload) {
  const analysis = payload.squat_analysis, finding = analysis.primary_finding, reps = analysis.repetitions || [];
  $("resultFileName").textContent = state.file?.name || "当前视频";
  $("diagnosisKicker").textContent = analysis.status === "INSUFFICIENT" ? "先解决拍摄问题" : "这组先看这一点";
  $("findingTitle").textContent = finding.title; $("findingObservation").textContent = finding.observation;
  $("findingMeaning").textContent = finding.meaning; $("findingCue").textContent = finding.cue;
  $("evidenceNote").textContent = finding.evidence_range ? `对应画面：第 ${finding.evidence_range.start_frame + 1}–${finding.evidence_range.end_frame + 1} 帧，最低点是第 ${finding.evidence_range.focus_frame + 1} 帧。` : "本次没有可回放的动作片段。";
  $("metricGrid").innerHTML = metricDefinitions.map(([key, title, unit, note]) => {
    const value = analysis.metrics?.[key];
    return value === null || value === undefined ? "" : `<article class="metric-card"><small>${title}</small><strong>${value}<i>${unit}</i></strong><span>${note}</span></article>`;
  }).join("");
  $("metricSection").hidden = !Object.keys(analysis.metrics || {}).length; $("repDetails").hidden = !reps.length;
  $("repList").innerHTML = reps.map((rep, index) => `<button type="button" data-frame="${rep.bottom_frame}"><b>第 ${index + 1} 次 · ${rep.depth_label}</b><span>最低点第 ${rep.bottom_frame + 1} 帧 · ${rep.duration_s.toFixed(2)} 秒</span></button>`).join("");
  $("limitationList").innerHTML = (analysis.limitations || []).map((item) => `<li>${item}</li>`).join("");
  $("technicalFacts").textContent = `分析模型：${payload.provenance.analysis_pose_model}；画面骨架：${payload.provenance.display_pose_model}；看清 ${analysis.usable_pose_frames}/${analysis.sampling.sampled_frame_count} 帧；每秒分析约 ${analysis.sampling.sampled_fps} 帧；拍摄角度：${analysis.camera_view_label}。`;
  const range = finding.evidence_range, last = payload.metadata.frame_count - 1;
  $("timeline").min = range?.start_frame ?? 0; $("timeline").max = Math.min(range?.end_frame ?? last, last); $("timeline").value = range?.focus_frame ?? 0;
  seekFrame(Number($("timeline").value)); $("results").hidden = false; $("results").scrollIntoView({ behavior: "smooth", block: "start" });
}

function poseAt(frameIndex) {
  const analysis = state.result?.squat_analysis, stride = analysis?.sampling?.stride || 1;
  return MotionPose.frameAt(analysis?.frames || [], frameIndex, Math.max(4, stride * 3));
}
function seekFrame(frameIndex) {
  if (!state.result) return;
  const video = $("evidenceVideo"), fps = state.result.metadata.fps;
  frameIndex = Math.max(Number($("timeline").min), Math.min(frameIndex, Number($("timeline").max)));
  video.currentTime = Math.max(0, frameIndex / fps); $("timeline").value = frameIndex;
}
function drawPose(frameIndex) {
  if (!state.result) return;
  const canvas = $("poseCanvas"), ctx = canvas.getContext("2d"), rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, rect.width, rect.height);
  const source = { width: state.result.metadata.width, height: state.result.metadata.height };
  const display = { width: video.videoWidth || source.width, height: video.videoHeight || source.height };
  const viewport = { width: rect.width, height: rect.height };
  const videoScale = Math.min(viewport.width / display.width, viewport.height / display.height);
  const videoX = (viewport.width - display.width * videoScale) / 2, videoY = (viewport.height - display.height * videoScale) / 2;
  ctx.fillStyle = "#050706"; ctx.fillRect(0, 0, viewport.width, viewport.height);
  if (video.readyState >= 2) {
    ctx.drawImage(video, videoX, videoY, display.width * videoScale, display.height * videoScale);
    canvas.parentElement.classList.add("composited");
  }
  const keypoints = poseAt(frameIndex)?.pose?.keypoints || [];
  ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.strokeStyle = "#56e38b";
  for (const [a, b] of SKELETON) {
    if ((keypoints[a]?.confidence || 0) < .25 || (keypoints[b]?.confidence || 0) < .25) continue;
    const from = MotionPose.fitPoint(keypoints[a], viewport, source, display), to = MotionPose.fitPoint(keypoints[b], viewport, source, display);
    ctx.beginPath(); ctx.moveTo(from.x, from.y); ctx.lineTo(to.x, to.y); ctx.stroke();
  }
  ctx.fillStyle = "#d7ff62"; keypoints.forEach((point) => { if ((point.confidence || 0) >= .25) { const fitted = MotionPose.fitPoint(point, viewport, source, display); ctx.beginPath(); ctx.arc(fitted.x, fitted.y, 4, 0, Math.PI * 2); ctx.fill(); } });
  const fps = state.result.metadata.fps; $("frameReadout").textContent = `第 ${frameIndex + 1} 帧 · ${(frameIndex / fps).toFixed(2)} 秒`;
  const bottom = (state.result.squat_analysis.repetitions || []).some((rep) => Math.abs(rep.bottom_frame - frameIndex) <= Math.max(1, state.result.squat_analysis.sampling.stride));
  $("phaseBadge").textContent = bottom ? "深蹲最低点" : "连续动作证据";
}
function stopEvidence() {
  state.evidencePlaying = false; if (state.animationFrame) cancelAnimationFrame(state.animationFrame);
  if (state.videoFrame && $("evidenceVideo")?.cancelVideoFrameCallback) $("evidenceVideo").cancelVideoFrameCallback(state.videoFrame);
  state.animationFrame = null; state.videoFrame = null;
  $("evidenceVideo")?.pause(); if ($("playEvidence")) $("playEvidence").textContent = "播放证据";
}
function requestEvidenceFrame() {
  const video = $("evidenceVideo");
  if (video.requestVideoFrameCallback) state.videoFrame = video.requestVideoFrameCallback(animateEvidence);
  else state.animationFrame = requestAnimationFrame(() => animateEvidence(0, { mediaTime: video.currentTime }));
}
function animateEvidence(_now, metadata) {
  if (!state.evidencePlaying || !state.result) return;
  const video = $("evidenceVideo"), fps = state.result.metadata.fps, frame = Math.round((metadata?.mediaTime ?? video.currentTime) * fps), end = Number($("timeline").max);
  if (frame >= end || video.ended) { $("timeline").value = end; drawPose(end); stopEvidence(); return; }
  $("timeline").value = Math.max(Number($("timeline").min), Math.min(frame, end)); drawPose(frame); requestEvidenceFrame();
}
function toggleEvidence() {
  if (!state.result) return; if (state.evidencePlaying) return stopEvidence();
  const video = $("evidenceVideo"), start = Number($("timeline").min), fps = state.result.metadata.fps;
  if (video.currentTime * fps >= Number($("timeline").max)) video.currentTime = start / fps;
  state.evidencePlaying = true; $("playEvidence").textContent = "暂停"; video.play().then(requestEvidenceFrame).catch(stopEvidence);
}

$("videoInput").addEventListener("change", (event) => chooseFile(event.target.files?.[0]));
$("analyzeButton").addEventListener("click", analyze); $("resetButton").addEventListener("click", reset);
$("newVideoButton").addEventListener("click", () => { reset(); $("uploadSection").scrollIntoView({ behavior: "smooth" }); });
$("timeline").addEventListener("input", (event) => seekFrame(Number(event.target.value)));
$("prevFrame").addEventListener("click", () => seekFrame(Number($("timeline").value) - 1)); $("nextFrame").addEventListener("click", () => seekFrame(Number($("timeline").value) + 1));
$("playEvidence").addEventListener("click", toggleEvidence); $("evidenceVideo").addEventListener("seeked", () => !state.evidencePlaying && state.result && drawPose(Math.round($("evidenceVideo").currentTime * state.result.metadata.fps)));
$("repList").addEventListener("click", (event) => { const button = event.target.closest("button[data-frame]"); if (button) seekFrame(Number(button.dataset.frame)); });
window.addEventListener("resize", () => state.result && drawPose(Number($("timeline").value))); checkHealth();
