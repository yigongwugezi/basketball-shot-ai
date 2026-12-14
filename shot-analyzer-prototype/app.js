const $ = (id) => document.getElementById(id);
const videoInput = $("videoInput");
const chooseVideoButton = $("chooseVideoButton");
const analyzeButton = $("analyzeButton");
const resetButton = $("resetButton");
const videoPreview = $("videoPreview");
const emptyPreview = $("emptyPreview");
const qualityList = $("qualityList");
const pipelineList = $("pipelineList");
const videoInfoList = $("videoInfoList");
const analysisSummary = $("analysisSummary");
const coachSummary = $("coachSummary");
const flightVisualization = $("flightVisualization");
const flightSummary = $("flightSummary");
const flightStatus = $("flightStatus");
const trajectoryLegend = $("trajectoryLegend");
const framesGrid = $("framesGrid");
const releaseBallEvidence = $("releaseBallEvidence");
const ballTrackEvidence = $("ballTrackEvidence");
const releaseFusionEvidence = $("releaseFusionEvidence");
const rawDeveloperDetails = $("rawDeveloperDetails");
const frameInspector = $("frameInspector");
const denseObservationSummary = $("denseObservationSummary");
const previousObservationFrame = $("previousObservationFrame");
const nextObservationFrame = $("nextObservationFrame");
const playObservationFrames = $("playObservationFrames");
const observationFramePosition = $("observationFramePosition");
const observationFrameSlider = $("observationFrameSlider");
const observationFrameCanvas = $("observationFrameCanvas");
const observationFrameStatus = $("observationFrameStatus");
const observationFrameRaw = $("observationFrameRaw");
const observationTimeline = $("observationTimeline");
const metricsList = $("metricsList");
const imageModal = $("imageModal");
const imageModalImg = $("imageModalImg");
const imageModalClose = $("imageModalClose");
const serviceDot = $("serviceDot");
const serviceStatus = $("serviceStatus");
const serviceRetry = $("serviceRetry");
const selectedFileLabel = $("selectedFileLabel");
const selectedFileHint = $("selectedFileHint");
const browseFileLabel = $("browseFileLabel");
const shotDistance = $("shotDistance");
const shotConcern = $("shotConcern");
const analysisProgress = $("analysisProgress");
const progressTitle = $("progressTitle");
const progressTime = $("progressTime");
const progressBar = $("progressBar");
const progressHint = $("progressHint");
const appNotice = $("appNotice");
const dropzone = document.querySelector(".dropzone");
const captureCard = document.querySelector(".capture-card");
const dropIcon = document.querySelector(".drop-icon");
const processedReview = $("processedReview");
const processedReviewCanvas = $("processedReviewCanvas");
const processedReviewEvent = $("processedReviewEvent");
const processedReviewLegend = $("processedReviewLegend");
const processedReviewJumps = $("processedReviewJumps");
const processedReviewGuide = $("processedReviewGuide");
const processedReviewPrevious = $("processedReviewPrevious");
const processedReviewPlay = $("processedReviewPlay");
const processedReviewNext = $("processedReviewNext");
const processedReviewPosition = $("processedReviewPosition");
const processedReviewSpeed = $("processedReviewSpeed");
const processedReviewSlider = $("processedReviewSlider");
const processedReviewStats = $("processedReviewStats");
const processedReviewNote = $("processedReviewNote");
const resultsSection = $("results");
const captureScopeNotice = $("captureScopeNotice");
const secondaryFindings = $("secondaryFindings");
const detailHeadingLabel = $("detailHeadingLabel");
const downloadReportButton = $("downloadReportButton");
const copySummaryButton = $("copySummaryButton");
const analyzeAnotherButton = $("analyzeAnotherButton");
const resultsFileName = $("resultsFileName");
const ui = window.BasketballUI;
coachSummary.before(processedReview);
const enableMultiShot = false; // Retained for the later multi-shot feature.
const analysisAnglesSection = document.createElement("section");
analysisAnglesSection.id = "shot-analysis-angles";
analysisAnglesSection.className = "shot-analysis-angles";
analysisAnglesSection.hidden = true;
coachSummary.after(analysisAnglesSection);
const shotSessionSection = document.createElement("section");
shotSessionSection.className = "shot-session-summary";
shotSessionSection.hidden = true;
coachSummary.after(shotSessionSection);
const shotSessionHistory = [];

const pipelineSteps = ["读取视频信息", "检查拍摄适用性", "定位动作关键帧", "分析篮球与人体动作", "生成训练反馈"];

let videoUrl = null;
let selectedFile = null;
let activeFrameIndex = 0;
let renderedFrames = [];
let denseObservationEvidence = null;
let observationFrameIndex = 0;
let observationRenderToken = 0;
let observationPlaybackTimer = null;
let diagnosisCode = null;
let diagnosisEvidenceFrames = [];
let diagnosisEvidenceIndex = 0;
let diagnosisEvidenceTimer = null;
let diagnosisEvidenceCrop = null;
let analysisProgressTimer = null;
let analysisStartedAt = null;
let processedReviewIndex = 0;
let processedReviewTimer = null;
let processedReviewToken = 0;
let processedReviewAction = null;
let processedReviewIdentityConfirmed = true;
let analysisBallIdentityConfirmed = true;
let inlineEvidenceStops = [];
let currentReport = null;
let currentCoachPlan = null;
let currentActionForPlan = null;
let serviceReady = false;
let analysisRunId = 0;
let analysisUserContext = null;

function currentUserContext() {
  return analysisUserContext || ui.normalizeUserContext({ shot_distance: shotDistance.value, concern: shotConcern.value });
}

function syncAnalyzeButton() {
  analyzeButton.disabled = !selectedFile || !serviceReady || analyzeButton.classList.contains("loading");
  if (!selectedFile) analyzeButton.textContent = "选择视频后开始分析";
  else if (!serviceReady) analyzeButton.textContent = "等待分析服务";
  else if (!analyzeButton.classList.contains("loading")) analyzeButton.textContent = "分析这次投篮";
}

function currentSummaryText() {
  if (!currentReport || !currentCoachPlan) return "";
  return ui.playerSummary(currentCoachPlan, currentActionForPlan, analysisBallIdentityConfirmed,
    selectedFile?.name || "投篮视频", currentUserContext());
}

async function copyCurrentSummary() {
  const text = currentSummaryText();
  if (!text) return;
  const originalLabel = copySummaryButton.textContent;
  copySummaryButton.disabled = true;
  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);
    textarea.select();
    copied = document.execCommand("copy");
    textarea.remove();
  }
  copySummaryButton.textContent = copied ? "已复制" : "复制失败";
  setTimeout(() => {
    copySummaryButton.textContent = originalLabel;
    copySummaryButton.disabled = false;
  }, 1800);
  showNotice(copied ? "结论已复制，可以直接发给老师或队友。" : "浏览器没有允许复制，请使用导出报告。", copied ? "success" : "error");
}

const inspectorSkeleton = [[5, 7], [7, 9], [6, 8], [8, 10], [5, 6], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];

const progressHints = [
  [0, "系统会读取画面、定位动作，并检查身体和篮球证据。"],
  [20, "还在查看身体动作和篮球位置，请稍等。"],
  [60, "仍在分析中，请保持页面打开。较长或复杂视频会更久。"],
];

function setServiceState(state, text) {
  serviceDot.className = state;
  serviceStatus.textContent = text;
}

function showNotice(message, state = "neutral") {
  appNotice.hidden = !message;
  appNotice.className = `app-notice ${state}`;
  appNotice.textContent = message || "";
}

function stopProgressTimer() {
  if (analysisProgressTimer) clearInterval(analysisProgressTimer);
  analysisProgressTimer = null;
}

function updateProgress(percent, title, hint) {
  progressBar.style.width = `${Math.min(Math.max(percent, 0), 100)}%`;
  if (title) progressTitle.textContent = title;
  if (hint) progressHint.textContent = hint;
}

function startAnalysisProgress() {
  stopProgressTimer();
  analysisStartedAt = Date.now();
  analysisProgress.hidden = false;
  analysisProgress.className = "analysis-progress running";
  showNotice("");
  updateProgress(36, "正在分析这次投篮", progressHints[0][1]);
  progressTime.textContent = "0 秒";
  analysisProgressTimer = setInterval(() => {
    const elapsed = Math.floor((Date.now() - analysisStartedAt) / 1000);
    const hint = [...progressHints].reverse().find(([threshold]) => elapsed >= threshold) || progressHints[0];
    updateProgress(36, "正在分析这次投篮", hint[1]);
    progressTime.textContent = `${elapsed} 秒`;
  }, 500);
}

function finishAnalysisProgress(ok, message) {
  stopProgressTimer();
  const elapsed = analysisStartedAt ? Math.max(1, Math.round((Date.now() - analysisStartedAt) / 1000)) : 0;
  analysisProgress.hidden = false;
  analysisProgress.className = `analysis-progress ${ok ? "complete" : "failed"}`;
  progressTime.textContent = elapsed ? `${elapsed} 秒` : "";
  updateProgress(ok ? 100 : 100, ok ? "分析完成" : "分析没有完成", message);
}

async function checkService() {
  serviceRetry.disabled = true;
  setServiceState("checking", "正在连接分析服务…");
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const health = await response.json();
    if (!health.ok) throw new Error();
    serviceReady = true;
    setServiceState("online", "分析服务已就绪");
    showNotice("");
    syncAnalyzeButton();
    return true;
  } catch {
    serviceReady = false;
    setServiceState("offline", "分析服务未连接 · 点击重试");
    showNotice("当前只能预览视频；启动分析服务后，点击右上角重新连接。", "neutral");
    syncAnalyzeButton();
    return false;
  } finally {
    serviceRetry.disabled = false;
  }
}

function statusLabel(state, label) {
  return `<span class="status ${state}">${label}</span>`;
}

function setPipeline(doneCount = 0) {
  pipelineList.innerHTML = pipelineSteps.map((step, index) => `<li class="${index < doneCount ? "done" : ""}">${step}</li>`).join("");
}

function renderWaitingState() {
  analysisSummary.className = "analysis-summary waiting";
  analysisSummary.innerHTML = `<div><p class="eyebrow">为什么这样判断</p><h2>等待视频分析</h2><p class="section-copy">分析完成后，这里只显示与主要结论有关的数据。</p></div>`;
  coachSummary.className = "diagnosis-hero waiting";
  coachSummary.innerHTML = `<div><p class="eyebrow">你的分析结果</p><h2>上传视频后，最重要的发现会显示在这里</h2><p class="section-copy">你会先看到自己的证据画面和一条训练建议，详细数字按需展开。</p></div>`;
  qualityList.innerHTML = `<div class="empty-state compact">上传视频后显示拍摄适用性。</div>`;
  videoInfoList.innerHTML = `<div class="empty-state compact">暂无视频信息</div>`;
  flightStatus.className = "status neutral";
  flightStatus.textContent = "等待分析";
  trajectoryLegend.hidden = true;
  flightVisualization.innerHTML = `<div class="empty-state">分析后，这里会显示系统实际看到的篮球路线。</div>`;
  flightSummary.innerHTML = "";
}

function formatNumber(value, digits, unit = "") {
  return value != null && Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)}${unit ? ` ${unit}` : ""}` : "—";
}

function renderVideoInfo(meta = {}) {
  const width = meta.width ?? videoPreview.videoWidth ?? 0;
  const height = meta.height ?? videoPreview.videoHeight ?? 0;
  const duration = meta.duration ?? videoPreview.duration ?? 0;
  const fps = meta.fps;
  videoInfoList.innerHTML = [
    ["时长", formatNumber(duration, 2, "秒")],
    ["分辨率", width && height ? `${width} × ${height}` : "—"],
    ["画面方向", width && height ? (width >= height ? "横屏" : "竖屏") : "—"],
    ["帧率", fps != null ? formatNumber(fps, 1, "fps（帧/秒）") : "分析后读取"],
  ].map(([label, value]) => `<div><span>${label}</span><strong>${value}</strong></div>`).join("");
}

function renderLocalSuitability() {
  qualityList.innerHTML = `<div class="quality-item"><div><strong>视频已读取</strong><small>分析完成后，会说明哪些内容看清了、哪些结果不能使用。</small></div>${statusLabel("neutral", "待分析")}</div>`;
  renderVideoInfo();
}

function localVideoNotice(file) {
  const duration = Number(videoPreview.duration) || 0;
  const width = Number(videoPreview.videoWidth) || 0;
  const height = Number(videoPreview.videoHeight) || 0;
  const notes = [];
  if (duration > 15) notes.push("视频较长，仍会分析；只保留一次 3–10 秒的完整投篮会更快");
  else if (duration > 0 && duration < 2) notes.push("视频较短，仍会分析；请确认准备、离手和随挥都在画面里");
  if (width && height && height > width) notes.push("竖屏仍可尝试；横屏通常更容易同时拍全球员和球路");
  if (width && height && Math.min(width, height) < 480) notes.push("画面较小，远处篮球可能不容易看清");
  return {
    message: notes.length ? `已读取：${file.name}。${notes.join("；")}。` : `已读取：${file.name}，可以开始分析。`,
    state: notes.length ? "neutral" : "success",
  };
}

function suitabilityItem(title, detail, state, label) {
  return `<div class="quality-item"><div><strong>${title}</strong><small>${detail}</small></div>${statusLabel(state, label)}</div>`;
}

function renderSuitability(report) {
  const measurement = report.release_measurement;
  const track = report.ball_track_evidence;
  const level = ui.qualification(measurement);
  const camera = report.camera;
  const detected = Number(track?.detection_frame_count || 0);
  const requested = Number(track?.requested_frame_count || 0);
  const trajectoryQuality = report.ball_trajectory_quality;
  const shotBallVisible = ui.analysisSummary(measurement, track, trajectoryQuality).trajectoryReady;
  const trackMeta = ui.trackStatus(track, measurement);
  const identityConfirmed = ui.ballIdentityStatus(report.p_eye, report.action_sequence) === "CONFIRMED";
  const actionAvailable = report.action_sequence?.status === "AVAILABLE";
  const poseView = ui.detectPoseViewContext(report.action_sequence, report.dense_ball_observations?.frames);
  const viewLabel = camera?.view_label || "暂时无法判断拍摄角度";
  const viewState = camera?.angle_reliability === "medium" ? "ok" : "warn";
  const routeReady = Boolean(trajectoryQuality?.flight_trajectory_ready && identityConfirmed);
  const routeDetail = identityConfirmed
    ? trackMeta.text
    : detected
      ? "找到了一些可能的篮球位置，但不能确认它们连续属于这次投篮，所以不把它们连成球路。"
      : "没有找到足够的篮球位置，当前没有球路。";
  const restrictedViewName = poseView.status === "FRONT_VIEW" ? "投手正对镜头" : "投手背向镜头";
  const restrictedViewDetail = routeReady
    ? `${restrictedViewName}；可以回看篮球路线，但侧面动作顺序、肘部路径和身体前后倾斜暂不评价。`
    : detected
      ? `${restrictedViewName}，而且还没有确认篮球路线；目前只回看身体动作和可能的篮球位置。`
      : `${restrictedViewName}，而且球路也没看清；目前只回看能看清的身体动作。`;
  const restrictedViewLabel = routeReady ? "球路可看" : detected ? "找到可能位置" : "只看动作";
  const physicsDetail = routeReady
    ? level === "UNQUALIFIED" ? "路线可以看，但画面缺少真实距离参照，所以不显示速度和角度。" : "这段视频可以测量速度和角度。"
    : shotBallVisible ? "篮球中间缺失较多，所以不显示速度和角度。" : actionAvailable
      ? "出手附近没有完整球路，所以不显示速度和角度；身体动作仍可分析。"
      : "没有确认完整投篮和离手时刻，所以不显示速度或角度。";
  const cameraItem = !actionAvailable
    ? suitabilityItem("拍摄角度", `${viewLabel}；但这段视频没有确认到完整投篮，暂时不能据此做动作诊断。`, "warn", "缺少完整投篮")
    : ["REAR_VIEW", "FRONT_VIEW"].includes(poseView.status)
      ? suitabilityItem("拍摄角度", restrictedViewDetail, "warn", restrictedViewLabel)
      : suitabilityItem("拍摄角度", viewLabel, viewState, camera ? (viewState === "ok" ? "可以分析" : "需要注意") : "没有判断");
  const items = [
    cameraItem,
    identityConfirmed
      ? suitabilityItem("篮球是否看清", requested ? `整段 ${report.metadata?.frame_count ?? requested} 帧视频中，有 ${detected} 帧确认是这次投篮的篮球。` : "没有连续找到篮球。", detected ? "ok" : "warn", detected ? "已确认" : "没看清")
      : suitabilityItem("篮球是否看清", detected ? `系统在 ${detected} 帧画面中找到了可能的篮球位置，但不能确认它们始终是同一个球。` : "没有连续找到篮球。", "warn", detected ? "找到可能位置" : "没看清"),
    suitabilityItem("篮球路线", routeDetail, routeReady ? "ok" : "warn", routeReady ? "较完整" : identityConfirmed && shotBallVisible ? "不完整" : "没有路线"),
    suitabilityItem("速度和角度", physicsDetail, level === "HIGH" && routeReady ? "ok" : "warn", level === "HIGH" && routeReady ? "可以测量" : "暂不显示"),
  ];
  qualityList.innerHTML = items.join("");
  renderVideoInfo(report.metadata);
}

function renderCaptureScopeNotice(report) {
  const notice = ui.viewScopeNotice(report.action_sequence, report.dense_ball_observations?.frames, report.camera,
    ui.ballIdentityStatus(report.p_eye, report.action_sequence) === "CONFIRMED");
  if (!notice) {
    captureScopeNotice.hidden = true;
    captureScopeNotice.innerHTML = "";
    return;
  }
  captureScopeNotice.hidden = false;
  captureScopeNotice.innerHTML = `
    <div class="capture-scope-heading"><div><p class="eyebrow">这段视频能看什么</p><h2>${notice.title}</h2></div><span>拍摄提醒</span></div>
    <p>${notice.detail}</p>
    <div class="capture-scope-grid">
      <div><b>能看清的内容</b><span>${notice.allowed}</span></div>
      <div><b>这个角度看不准的内容</b><span>${notice.withheld}</span></div>
      <div><b>下次这样拍</b><span>${notice.recommendation}</span></div>
    </div>`;
}

function metricCard(label, value, detail) {
  return `<div class="summary-metric"><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`;
}

function ruleValidationLabel(rule) {
  if (!rule) return "";
  if (rule.status === "PILOT_SINGLE") return `规则编号 ${rule.id} · 仍需更多样本验证`;
  if (rule.status === "AVAILABLE_SINGLE") return `规则编号 ${rule.id} · 只用于这一球`;
  return `规则编号 ${rule.id} · 仅在当前条件下使用`;
}

function renderAnalysisSummary(measurement, track, quality, action, identityConfirmed, eyeFailed = false) {
  if (!identityConfirmed || action?.release_event_status === "UNVERIFIED_FALLBACK") {
    const poseViewContext = ui.detectPoseViewContext(action, denseObservationEvidence?.frames);
    const posePlan = ui.coordinationV2Plan({ ...action, pose_track: currentReport?.p_eye?.pose_track, pose_view_context: poseViewContext }, false);
    if (posePlan.status === "POSE_ONLY") {
      analysisSummary.className = "analysis-summary unqualified";
      analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">身体动作</p><h2>身体动作能看清，球还没看准</h2><p class="section-copy">${escapeReportHtml(posePlan.primary.detail)} 球从手边离开的过程还没看清，暂时判断不了球和身体的先后，也算不准球速与出手角度。</p></div>${statusLabel("warn", "只看身体动作")}</div>`;
      return;
    }
  }
  if (eyeFailed) {
    analysisSummary.className = "analysis-summary unqualified";
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">分析未完成</p><h2>这次动作分析没有完成</h2><p class="section-copy">暂时没能生成动作建议。原视频还在，可以回看或稍后重试。</p></div>${statusLabel("warn", "请重试")}</div>`;
    return;
  }
  const model = ui.analysisSummary(measurement, track, quality);
  if (ui.detectReleaseTrackReattachment(action, denseObservationEvidence?.frames)) {
    analysisSummary.className = "analysis-summary unqualified";
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">篮球没跟准</p><h2>球离手的过程还要再看清</h2><p class="section-copy">标出的球位先远离手部，又突然跳回手边。这条路线有错接的可能，暂时不用它判断出手顺序。</p></div>${statusLabel("warn", "球位没有接上")}</div>`;
    return;
  }
  if (!action || action.status !== "AVAILABLE") {
    analysisSummary.className = "analysis-summary unqualified";
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">判断依据</p><h2>没有确认到完整投篮</h2><p class="section-copy">投篮的完整过程还没看清，暂时给不了动作建议。可以回看原视频，检查准备到落地有没有拍全。</p></div>${statusLabel("warn", "投篮过程没看全")}</div>`;
    return;
  }
  if (action?.status === "AVAILABLE" && action.release_event_status === "UNVERIFIED_FALLBACK") {
    analysisSummary.className = "analysis-summary unqualified";
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">判断依据</p><h2>身体动作可以回看，但没看清球何时离手</h2><p class="section-copy">因此这次只显示回放，不判断出手先后，也不测速度和角度。</p></div>${statusLabel("warn", "信息不足")}</div>`;
    return;
  }
  if (action?.timing_quality?.supports_physical_timing === false) {
    analysisSummary.className = "analysis-summary unqualified";
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">视频里有定格</p><h2>可以回看姿势，暂时判断不了节奏</h2><p class="section-copy">视频有较长的定格或重复画面，不能按播放时间推算动作快慢。要比较出手节奏和球速，请用未经慢放或定格的原视频。</p></div>${statusLabel("warn", "需要正常速度视频")}</div>`;
    return;
  }
  const poseView = ui.detectPoseViewContext(action, denseObservationEvidence?.frames);
  const routeReady = Boolean(identityConfirmed && model.trajectoryReady);
  const fullyQualified = Boolean(identityConfirmed && model.qualified);
  const movingCollectionStart = identityConfirmed ? ui.detectMovingShotCollectionStart(action, denseObservationEvidence?.frames) : null;
  const contextPlan = ui.coachPlan({ ...action, moving_collection_start_frame: movingCollectionStart, pose_view_context: poseView });
  if (contextPlan.primary?.code === "moving_shot_context") {
    analysisSummary.className = `analysis-summary ${routeReady ? "qualified" : "unqualified"}`;
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">移动中的投篮</p><h2>先看收球后的脚步和出手</h2><p class="section-copy">可以回看收球、起跳、离手和随挥${routeReady ? "，以及拍清的篮球路线" : ""}。助跑本身会带来身体移动，是否失去平衡还要结合落地再看。</p></div>${statusLabel(routeReady ? "ok" : "warn", routeReady ? "球路可看" : "只看动作")}</div>`;
    return;
  }
  if (["REAR_VIEW", "FRONT_VIEW"].includes(poseView.status)) {
    const frontView = poseView.status === "FRONT_VIEW";
    analysisSummary.className = `analysis-summary ${routeReady ? "qualified" : "unqualified"}`;
    analysisSummary.innerHTML = `<div class="summary-heading"><div><p class="eyebrow">${frontView ? "从正面拍" : "从背面拍"}</p><h2>这个角度先看离手和随挥</h2><p class="section-copy">可以回看离手前后拍清的动作${routeReady ? "，以及拍清的篮球路线" : ""}。身体前后倾斜、肘部移动和侧面动作顺序还需要侧面画面。</p></div>${statusLabel(routeReady ? "ok" : "warn", routeReady ? "球路可看" : "只看动作")}</div>`;
    return;
  }
  analysisSummary.className = `analysis-summary ${fullyQualified || routeReady ? "qualified" : "unqualified"}`;
  if (fullyQualified) {
    analysisSummary.innerHTML = `
      <div class="summary-heading"><div><p class="eyebrow">判断依据</p><h2>这次的动作和篮球信息足够</h2><p class="section-copy">下面只列出与主要建议直接有关的内容。</p></div>${statusLabel(model.level === "HIGH" ? "ok" : "warn", model.reliabilityLabel)}</div>`;
    return;
  }
  analysisSummary.innerHTML = routeReady ? `
    <div class="summary-heading"><div><p class="eyebrow">判断依据</p><h2>${quality?.flight_trajectory_ready ? "身体动作可以分析，篮球路线也可以回看" : "身体动作可以分析，只看到了部分篮球"}</h2><p class="section-copy">${quality?.flight_trajectory_ready ? "篮球路线已经画出；速度和角度只有在条件足够时才显示。" : "篮球中间缺失较多，所以不用它判断速度或角度。"}</p></div>${statusLabel(quality?.flight_trajectory_ready ? "ok" : "warn", quality?.flight_trajectory_ready ? "路线可看" : "只看动作")}</div>` : `
    <div class="summary-heading"><div><p class="eyebrow">判断依据</p><h2>这次只使用看清的身体动作</h2><p class="section-copy">篮球路线不完整，所以不会拿球速或角度解释动作。</p></div>${statusLabel("warn", "只看动作")}</div>`;
}

async function requestCoachAgentPlan(report, action, plan) {
  if (!plan?.available || action?.release_event_status === "UNVERIFIED_FALLBACK"
    || ["moving_shot_context", "rear_view_context", "front_view_context", "timing_context"].includes(plan.primary?.code)) return plan;
  const evidence = ui.buildCoachEvidencePackage(report, action, plan, currentUserContext());
  if (!evidence) return plan;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch("/api/coach", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(evidence),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(`Coach Agent 返回 ${response.status}`);
    return ui.applyCoachDecision(plan, await response.json());
  } finally {
    clearTimeout(timeout);
  }
}

function highlightCoachKeyword(value, phrases, tone) {
  const text = String(value ?? "");
  const keyword = (phrases || []).find((phrase) => text.includes(phrase));
  if (!keyword) return escapeReportHtml(text);
  const start = text.indexOf(keyword);
  return `${escapeReportHtml(text.slice(0, start))}<mark class="coach-keyword ${tone}">${escapeReportHtml(keyword)}</mark>${escapeReportHtml(text.slice(start + keyword.length))}`;
}

function renderAnalysisAngles(action) {
  const items = ui.shotAnalysisAngles(currentReport, action, analysisBallIdentityConfirmed);
  analysisAnglesSection.hidden = !items.length;
  analysisAnglesSection.innerHTML = items.length ? `<h2>这一球的动作关系</h2><div class="shot-angle-grid">${items.map((item, index) => `<article class="shot-angle-card"><div class="shot-angle-clip inline-evidence-host" data-angle-clip="${index}"></div><div class="shot-angle-copy"><h3>${escapeReportHtml(item.title)}</h3><p>${escapeReportHtml(item.observation)}</p><small>${escapeReportHtml(item.note)}</small>${Number.isFinite(item.frameIndex) ? `<button type="button" data-angle-frame="${item.frameIndex}">在完整动作中回看第 ${item.frameIndex + 1} 帧</button>` : ""}</div></article>`).join("")}</div>` : "";
  analysisAnglesSection.querySelectorAll("[data-angle-clip]").forEach(host => {
    const item = items[Number(host.dataset.angleClip)];
    mountInlineEvidence(host, action, { ...item, frameIndex: item.startFrame });
  });
  analysisAnglesSection.querySelectorAll("[data-angle-frame]").forEach(button => button.addEventListener("click", () => {
    const index = (denseObservationEvidence?.frames || []).findIndex(frame => frame.frame_index === Number(button.dataset.angleFrame));
    if (index < 0) return;
    processedReview.open = true;
    selectProcessedReviewFrame(index);
    processedReview.scrollIntoView({ behavior: "smooth", block: "start" });
  }));
}

function renderShotSession(action, plan) {
  if (!currentReport) return;
  const context = currentUserContext();
  const view = action?.pose_view_context?.status;
  const qualified = plan.available && action?.pose_identity_continuity?.status !== "UNSTABLE" && plan.primary?.code && !["moving_shot_context", "rear_view_context", "front_view_context", "timing_context", "pose_only_observation"].includes(plan.primary.code);
  shotSessionHistory.push({
    fingerprint: currentReport.analysis_provenance?.source_fingerprint,
    name: selectedFile?.name || "投篮视频",
    title: ui.playerReport(plan).title,
    code: qualified ? plan.primary.code : null,
    setup: qualified && context.shot_distance && action.shooting_side && view ? `${context.shot_distance}|${action.shooting_side}|${view}` : null,
  });
  const session = ui.shotSessionSummary(shotSessionHistory);
  shotSessionSection.hidden = !session;
  if (!session) return;
  shotSessionSection.innerHTML = `<h2>这一组投篮</h2><p>本页已分析 ${session.records.length} 条不同视频。只在距离、投篮侧和拍摄角度一致且动作可判断时，对照重复出现的观察。</p>
    ${session.repeated.length ? `<p><b>重复出现：</b>${session.repeated.map(item => `${escapeReportHtml(item.title)}（${item.count}/${session.comparableCount} 球）`).join("；")}</p>` : `<p>${session.comparableCount < 2 ? "同条件下还不足两球，先保留逐球记录。" : "同条件下暂未出现重复的主要观察。"}</p>`}
    <ol>${session.records.map(item => `<li><span>${escapeReportHtml(item.name)}</span><b>${escapeReportHtml(item.title)}</b></li>`).join("")}</ol><small>仅统计当前页面已完成的分析；刷新后不会保留。它不表示命中率或训练效果。</small>`;
}

function renderCoachSummary(action, measurement, identityConfirmed = true, planOverride = null, eyeFailed = false) {
  stopInlineEvidence();
  analysisBallIdentityConfirmed = identityConfirmed;
  const derivedBallLoading = action && identityConfirmed ? ui.detectBallLoadingSequence(action, denseObservationEvidence?.frames) : null;
  const movingCollectionStart = action && identityConfirmed ? ui.detectMovingShotCollectionStart(action, denseObservationEvidence?.frames) : null;
  const poseViewContext = action ? ui.detectPoseViewContext(action, denseObservationEvidence?.frames) : null;
  const actionForPlan = action ? {
    ...action,
    pose_track: currentReport?.p_eye?.pose_track,
    ball_loading_sequence: derivedBallLoading || action.ball_loading_sequence,
    moving_collection_start_frame: movingCollectionStart,
    pose_view_context: poseViewContext,
    release_track_consistency: ui.detectReleaseTrackReattachment(action, denseObservationEvidence?.frames),
  } : action;
  const needsPoseOnlyPlan = !identityConfirmed || actionForPlan?.release_event_status === "UNVERIFIED_FALLBACK";
  const posePlan = needsPoseOnlyPlan ? ui.coordinationV2Plan(actionForPlan, false) : null;
  const plan = eyeFailed && posePlan?.status !== "POSE_ONLY" ? {
    available: false,
    status: "WITHHELD",
    headline: "这次视觉分析没有完成",
    primary: null,
    reviews: [{ title: "动作分析暂时出错", detail: "分析暂时出错，还没有生成动作建议。原视频仍可回看。" }],
    strengths: [],
    drill: "视频仍保留，可以稍后点击“重新分析”。如果反复失败，请检查分析服务。",
    impact: "身体动作和球离手的过程还没分析完，可以稍后重试。",
    ideal: null,
  } : identityConfirmed && planOverride ? planOverride : posePlan || ui.coordinationV2Plan(actionForPlan, identityConfirmed);
  currentCoachPlan = plan;
  currentActionForPlan = actionForPlan;
  const reviewOnly = action?.release_event_status === "UNVERIFIED_FALLBACK";
  diagnosisCode = plan.primary?.focusCode || plan.primary?.code || null;
  coachSummary.className = `diagnosis-hero ${plan.available ? "ready" : "unavailable"}`;
  const primary = plan.primary || plan.reviews[0];
  const torsoObservation = ["loading_torso_lean", "torso_change"].includes(primary?.code);
  const agentApplied = Boolean(plan.coachAgent?.applied);
  const plainHeadline = plan.headline.replace(/^本次先处理[：:]\s*/, "");
  const stages = ui.shotStoryboard(actionForPlan, plan, denseObservationEvidence?.frames || []);
  const isContextOnly = ["moving_shot_context", "rear_view_context", "front_view_context", "pose_only_observation", "pose_only_body_sequence", "timing_context"].includes(primary?.code);
  const contextLabel = ["pose_only_observation", "pose_only_body_sequence"].includes(primary?.code) ? "身体动作观察"
    : primary?.code === "timing_context" ? "视频含定格或重复画面"
    : ["rear_view_context", "front_view_context"].includes(primary?.code) ? "机位影响判断" : "先看收球和移动的过程";
  const maturity = plan.status === "SINGLE_OBSERVATION"
    ? { label: "动作观察", tone: "neutral", note: "这项描述画面中的姿态变化，是否需要调整要结合多次投篮和自己的感受。" }
    : !plan.available
    ? { label: "关键动作还没看清", tone: "neutral", note: "先保留原动作，回看完整视频，看看准备、出手和落地有没有拍全。" }
    : isContextOnly
    ? { label: contextLabel, tone: "neutral", note: "先回看拍清的动作，再按下面的提示决定下一步。" }
    : ui.diagnosticMaturity(primary?.rule);
  const heroEyebrow = agentApplied ? "这一球的动作建议" : isContextOnly ? "这段视频能看什么" : "这一球先看这里";
  const idealLabel = isContextOnly ? "这种画面应该怎么看" : "下一球可以怎么试";
  const practiceLabel = !plan.available ? "如果要继续分析" : isContextOnly ? "下一步怎么分析" : "下一球这样做";
  const presentation = ui.coachPresentation(plan);
  const conditionalInference = ui.conditionalInference(plan);
  const playerCopy = ui.playerReport(plan);
  const headline = highlightCoachKeyword(playerCopy.title, presentation.headline, presentation.tone);
  const observation = highlightCoachKeyword(playerCopy.observation, presentation.evidence, presentation.tone);
  const cue = highlightCoachKeyword(playerCopy.cue, presentation.cue, "action");
  const userContext = currentUserContext();
  const contextGuidance = ui.userContextGuidance(userContext);
  const referenceMarkup = playerCopy.references.length ? `<section class="rule-basis"><h3>${torsoObservation ? '这些资料能解释什么' : '这条判断和建议的依据'}</h3>${playerCopy.evidenceNote ? `<p>${escapeReportHtml(playerCopy.evidenceNote)}</p>` : ''}<ul>${playerCopy.references.map(source => `<li><a href="${escapeReportHtml(source.url)}" target="_blank" rel="noopener noreferrer">${escapeReportHtml(source.title)}</a> · ${escapeReportHtml(source.kind)}<p>${escapeReportHtml(source.citation)} · ${escapeReportHtml(source.role)}</p><p><b>具体发现：</b>${escapeReportHtml(source.finding)}</p><p><b>与这一球的关系：</b>${escapeReportHtml(source.relevance)}</p><p class="report-tip"><b>研究范围：</b>${escapeReportHtml(source.scope)}</p><p><small>原文位置：${escapeReportHtml(source.locator)}</small></p></li>`).join('')}</ul></section>` : '';
  const practiceMarkup = playerCopy.practice ? `<section class="rule-basis"><h3>下一组怎么比较</h3><p>${escapeReportHtml(playerCopy.practice)}</p></section>` : '';
  const stageMarkup = stages.length ? `
    <section class="diagnosis-stage-details">
      <h3>把这一球分段看</h3><p>每段先看动作，再读下面的解释。</p>
      <nav class="diagnosis-stage-timeline" aria-label="动作片段">${stages.map((stage, index) => `<button type="button" data-stage-jump="${index}">${index + 1}. ${escapeReportHtml(stage.title)} · 第 ${stage.startFrame + 1}～${stage.endFrame + 1} 帧</button>`).join("")}</nav>
      <div class="diagnosis-stages">
        <div class="diagnosis-stage-grid">${stages.map((stage, index) => `
        <article class="diagnosis-stage-card" id="diagnosis-stage-${index}">
          <div class="inline-evidence-host diagnosis-stage-evidence" data-diagnosis-stage="${index}"></div>
          <div class="diagnosis-stage-copy"><span>第 ${stage.startFrame + 1}～${stage.endFrame + 1} 帧</span><h3>${escapeReportHtml(stage.title)}</h3><p>${escapeReportHtml(stage.note)}</p></div>
        </article>`).join("")}</div>
      </div>
    </section>` : "";
  coachSummary.innerHTML = `
    <header class="diagnosis-banner">
      <div class="diagnosis-eyebrow-row"><p class="eyebrow">${heroEyebrow}</p><span class="diagnosis-maturity ${maturity.tone}">${maturity.label}</span></div>
      <h2>${headline}</h2>
    </header>
    <div class="diagnosis-layout">
      <div class="evidence-player" id="diagnosisEvidencePlayer">
        <div class="evidence-stage"><div class="evidence-placeholder">${plan.available ? "正在准备对应画面…" : reviewOnly ? "可以在完整回放里查看身体和篮球；找到离手时刻后，才能分析出手。" : "这里没有找到能对应到完整投篮的关键画面。"}</div></div>
        <div class="evidence-caption"><span>对应画面</span></div>
      </div>
      <div class="diagnosis-copy">
        <div class="diagnosis-user-context"><span>你的目标</span><p>${escapeReportHtml(ui.userContextSummary(userContext))}</p><small>${escapeReportHtml(contextGuidance)}</small></div>
        <div class="plain-result main-observation"><span>判断依据</span><p>${observation}</p></div>
        <div class="practice-cue"><span>${practiceLabel}</span><p>${cue}</p>${plan.available && !isContextOnly ? `<button id="startRetestButton" type="button">按这个提示再看一球</button>` : ""}</div>
        <div class="diagnosis-scope"><span>这次看不清的细节</span><p>${escapeReportHtml(presentation.scope)}</p></div>
        <details class="diagnosis-explanation" open>
          <summary>${torsoObservation ? "要不要改" : conditionalInference ? "为什么这样建议" : "为什么这样建议"}</summary>
          <div class="plain-result"><span>对应画面</span><p>${escapeReportHtml(playerCopy.evidence)}</p></div>
          <div class="plain-result"><p>${escapeReportHtml(playerCopy.explanation)}</p></div>
          ${playerCopy.tip ? `<aside class="report-tip"><b>小提示</b><br>${escapeReportHtml(playerCopy.tip)}</aside>` : ""}
          <p class="single-video-note">${escapeReportHtml(maturity.note)}${agentApplied ? ` 文字建议由 AI 根据测量结果整理，未经真人教练确认。` : ""}</p>
        </details>
      </div>
    </div>${stageMarkup}${practiceMarkup}${referenceMarkup}
  `;
  $("startRetestButton")?.addEventListener("click", () => {
    const target = plainHeadline;
    const cue = playerCopy.cue;
    resetButton.click();
    showNotice(`复测目标：${target}。${cue}`, "success");
    document.querySelector(".capture-card")?.scrollIntoView({ behavior: "smooth", block: "center" });
  });
  renderSecondaryFindings(actionForPlan, plan);
  if (plan.available) setupDiagnosisEvidence(actionForPlan, plan);
  coachSummary.querySelectorAll("[data-diagnosis-stage]").forEach((host) => {
    const stage = stages[Number(host.dataset.diagnosisStage)];
    mountInlineEvidence(host, actionForPlan, { ...stage, code: stage.focus ? primary.code : "maintain", frameIndex: stage.startFrame });
  });
  coachSummary.querySelectorAll("[data-stage-jump]").forEach((button) => button.addEventListener("click", () => {
    const card = coachSummary.querySelector(`#diagnosis-stage-${button.dataset.stageJump}`);
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    card.querySelector('[data-inline="play"]')?.click();
  }));
  renderAnalysisAngles(actionForPlan);
  if (enableMultiShot) renderShotSession(actionForPlan, plan);
  return { actionForPlan, plan };
}

function stopInlineEvidence() {
  inlineEvidenceStops.forEach((stop) => stop());
  inlineEvidenceStops = [];
}

function showEvidenceFrameNotice(canvas, frame, loading = false) {
  delete canvas.dataset.frame;
  delete canvas.dataset.loading;
  delete canvas.dataset.loadError;
  canvas.dataset[loading ? "loading" : "loadError"] = "true";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", loading ? `正在加载第 ${frame.frame_index + 1} 帧` : `第 ${frame.frame_index + 1} 帧没有加载出来，可以先回看原视频`);
  const context = canvas.getContext("2d");
  context.save();
  context.fillStyle = "#15211d";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#fff";
  context.textAlign = "center";
  context.font = `${Math.max(14, Math.min(22, canvas.width / 28))}px sans-serif`;
  context.fillText(loading ? "正在加载这一帧" : "这一帧没有加载出来", canvas.width / 2, canvas.height / 2 - 10, canvas.width - 24);
  context.fillText(loading ? "稍后显示动作画面" : "可以先回看原视频", canvas.width / 2, canvas.height / 2 + 20, canvas.width - 24);
  context.restore();
}

function markEvidenceFrameLoaded(canvas, frame) {
  delete canvas.dataset.loadError;
  delete canvas.dataset.loading;
  canvas.dataset.frame = frame.frame_index;
  canvas.dataset.frameSource = frame.image_data_url;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", `第 ${frame.frame_index + 1} 帧动作画面。${ui.poseFrameNote(frame)}`);
}

function mountInlineEvidence(host, action, finding) {
  const allFrames = denseObservationEvidence?.frames || [];
  const center = finding.frameIndex ?? action?.release_frame;
  const radius = Math.max(10, Math.round((Number(denseObservationEvidence?.fps) || 30) * 0.45));
  const hasRange = Number.isFinite(finding.startFrame) && Number.isFinite(finding.endFrame);
  const frames = hasRange
    ? allFrames.filter((frame) => frame.frame_index >= finding.startFrame && frame.frame_index <= finding.endFrame && frame.image_data_url)
    : Number.isFinite(center) ? allFrames.filter((frame) => Math.abs(frame.frame_index - center) <= radius && frame.image_data_url) : [];
  const spec = ui.evidenceSpec(finding.code, action?.shooting_side);
  const crop = ui.evidenceCrop(frames, spec);
  if (!frames.length || !crop) {
    host.innerHTML = `<p class="inline-evidence-empty">对应画面太少，暂时无法生成这段回放。</p>`;
    return;
  }
  host.innerHTML = `<div class="inline-evidence-stage"><canvas></canvas><span>${spec.title}</span></div><div class="inline-evidence-controls"><small>第 — 帧</small><button type="button" data-inline="previous" aria-label="上一证据帧">−1 帧</button><button type="button" data-inline="play" aria-pressed="false">播放证据</button><button type="button" data-inline="next" aria-label="下一证据帧">+1 帧</button><label>速度 <select aria-label="证据回放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select></label></div>`;
  const canvas = host.querySelector("canvas");
  const eventLabel = host.querySelector(".inline-evidence-stage span");
  const position = host.querySelector("small");
  const play = host.querySelector('[data-inline="play"]');
  const speed = host.querySelector("select");
  let index = Math.max(0, frames.findIndex((frame) => frame.frame_index >= center));
  let timer = null;
  let token = 0;
  const render = () => {
    const frame = frames[index];
    const currentToken = ++token;
    position.textContent = `第 ${frame.frame_index + 1} 帧 · ${formatNumber(frame.timestamp, 2, "秒")}${frame.pose?.pose_observation_type === "ESTIMATED_SHORT_GAP" ? ` · ${ui.poseFrameNote(frame)}` : ""}`;
    const nearest = diagnosisEvents(action, spec).reduce((best, event) => !best || Math.abs(event.frame - frame.frame_index) < Math.abs(best.frame - frame.frame_index) ? event : best, null);
    const evidenceLabel = nearest && Math.abs(nearest.frame - frame.frame_index) <= 1 ? nearest.label : spec.title;
    eventLabel.textContent = spec.ball && !analysisBallIdentityConfirmed ? `${evidenceLabel} · 可能的篮球位置` : evidenceLabel;
    if (canvas.dataset.frame !== String(frame.frame_index) || canvas.dataset.frameSource !== frame.image_data_url) showEvidenceFrameNotice(canvas, frame, true);
    const image = new Image();
    image.onload = () => {
      if (currentToken !== token) return;
      markEvidenceFrameLoaded(canvas, frame);
      const resolved = resolvedCrop(crop, image);
      canvas.width = 480;
      canvas.height = 300;
      const context = canvas.getContext("2d");
      context.drawImage(image, resolved.x, resolved.y, resolved.width, resolved.height, 0, 0, canvas.width, canvas.height);
      drawFocusedPose(context, frame.pose, spec, resolved, canvas);
      const ballBox = frame.selected_ball_observation ? frame.bbox : frame.display_ball_estimate?.bbox;
      if (spec.ball && ballBox?.length === 4) {
        const [x1, y1, x2, y2] = ballBox;
        context.strokeStyle = frame.selected_ball_observation && analysisBallIdentityConfirmed ? "#d9ff56" : "#ffd28a";
        context.lineWidth = 3;
        context.setLineDash(frame.selected_ball_observation && analysisBallIdentityConfirmed ? [] : [8, 6]);
        context.strokeRect((x1 - resolved.x) * canvas.width / resolved.width, (y1 - resolved.y) * canvas.height / resolved.height, (x2 - x1) * canvas.width / resolved.width, (y2 - y1) * canvas.height / resolved.height);
        context.setLineDash([]);
      }
    };
    image.onerror = () => { if (currentToken === token) showEvidenceFrameNotice(canvas, frame); };
    image.src = frame.image_data_url;
  };
  const stop = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    play.textContent = index >= frames.length - 1 ? "重新播放" : "播放证据";
    play.setAttribute("aria-pressed", "false");
  };
  play.addEventListener("click", () => {
    if (timer) return stop();
    inlineEvidenceStops.forEach(stopOther => stopOther());
    if (index >= frames.length - 1) index = 0;
    const started = performance.now(), firstTime = frames[index].timestamp;
    const prefetch = ui.prefetchEvidenceFrames(frames, index);
    play.textContent = "暂停";
    play.setAttribute("aria-pressed", "true");
    const advance = () => {
      const time = firstTime + (performance.now() - started) / 1000 * Number(speed.value);
      while (index < frames.length - 1 && frames[index + 1].timestamp <= time) index++;
      prefetch(index);
      render();
      if (index >= frames.length - 1) return stop();
      timer = setTimeout(advance, 33);
    };
    advance();
  });
  host.querySelector('[data-inline="previous"]').addEventListener("click", () => { stop(); index = Math.max(0, index - 1); render(); });
  host.querySelector('[data-inline="next"]').addEventListener("click", () => { stop(); index = Math.min(frames.length - 1, index + 1); render(); });
  speed.addEventListener("change", stop);
  inlineEvidenceStops.push(stop);
  render();
}

function renderSecondaryFindings(action, plan) {
  const results = ui.playerReport(plan).supporting.map(item => ({ ...item, state: item.state || "finding" }));
  if (!plan.available || !results.length) {
    secondaryFindings.hidden = true;
    secondaryFindings.innerHTML = "";
    detailHeadingLabel.textContent = "更多内容";
    return;
  }
  detailHeadingLabel.textContent = "更多内容";
  secondaryFindings.hidden = false;
  secondaryFindings.open = true;
  const findingCount = results.filter((item) => item.state === "finding").length;
  const withheldCount = results.filter((item) => item.state === "withheld").length;
  const checkedCount = results.length - findingCount - withheldCount;
  const summaryTitle = findingCount ? `另外有 ${findingCount} 个动作值得留意` : "这一球的其他表现";
  const summaryDetail = `${findingCount ? `${findingCount} 个动作可以回看` : "没有发现其他明确问题"}${checkedCount ? ` · ${checkedCount} 个动作表现` : ""}${withheldCount ? ` · ${withheldCount} 处还没看清` : ""}`;
  secondaryFindings.innerHTML = `<summary><span><b>${summaryTitle}</b><small>${summaryDetail}</small></span><i aria-hidden="true"></i></summary><div class="detail-content"><div class="secondary-grid">${results.map((result, index) => {
    const observed = result.state === "observed";
    const withheld = result.state === "withheld";
    const maturity = observed ? { label: "画面中能看到" } : withheld ? { label: "这次没看清" } : ui.diagnosticMaturity(result.rule);
    return `<article class="secondary-card${observed || withheld ? ` compact ${result.state}` : ""}"><div><span>${observed ? "可见表现" : withheld ? "还没看清" : `观察 ${index + 1}`} · ${maturity.label}</span><h3>${result.title}</h3><p>${result.detail}</p>${result.tip ? `<aside class="report-tip"><b>小提示</b><br>${escapeReportHtml(result.tip)}</aside>` : ""}</div>${observed || withheld ? "" : `<div class="inline-evidence-host" data-finding-index="${index}"></div>`}</article>`;
  }).join("")}</div></div>`;
  secondaryFindings.querySelectorAll("[data-finding-index]").forEach((host) => mountInlineEvidence(host, action, results[Number(host.dataset.findingIndex)]));
}

function diagnosisEvents(action, spec) {
  const events = [
    ["collection", action?.moving_collection_start_frame ?? (Number.isFinite(action?.release_frame) ? action.release_frame - 15 : null), "收球后脚步"],
    ["deepest", action?.deepest_knee_bend?.frame_index, "下蹲最低点"],
    ["knee", action?.peak_knee_extension?.frame_index, "腿部主要伸展"],
    ["release", action?.release_frame, ui.releaseEventLabel(currentReport?.p_eye, action)],
    ["elbow", action?.peak_elbow_extension?.frame_index, "投篮臂主要伸展"],
    ["apex", action?.pelvis_apex?.frame_index, "身体最高点"],
    ["follow", Number.isFinite(action?.release_frame) ? action.release_frame + 6 : null, "出手后收手"],
    ["landing", action?.landing_observation?.landing_frame, "双脚回到地面"],
  ];
  return events.filter(([key, frame]) => spec.events.includes(key) && Number.isFinite(frame)).map(([, frame, label]) => ({ frame, label }));
}

function resolvedCrop(crop, image) {
  if (!crop) return { x: 0, y: 0, width: image.naturalWidth, height: image.naturalHeight };
  const width = Math.min(crop.width, image.naturalWidth);
  const height = Math.min(crop.height, image.naturalHeight);
  return {
    x: Math.max(0, Math.min(crop.x, image.naturalWidth - width)),
    y: Math.max(0, Math.min(crop.y, image.naturalHeight - height)),
    width,
    height,
  };
}

function drawFocusedPose(context, pose, spec, crop, canvas) {
  const points = pose?.keypoints || [];
  const estimated = pose?.pose_observation_type === "ESTIMATED_SHORT_GAP";
  const transform = (point) => ({
    x: (point.x - crop.x) * canvas.width / crop.width,
    y: (point.y - crop.y) * canvas.height / crop.height,
  });
  context.setLineDash(estimated ? [8, 6] : []);
  context.lineCap = "round";
  const draw = (segments, joints, color, lineWidth, radius) => {
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = lineWidth;
    segments.forEach(([a, b]) => {
      if ((points[a]?.confidence || 0) < 0.25 || (points[b]?.confidence || 0) < 0.25) return;
      const start = transform(points[a]);
      const end = transform(points[b]);
      context.beginPath();
      context.moveTo(start.x, start.y);
      context.lineTo(end.x, end.y);
      context.stroke();
    });
    joints.forEach((index) => {
      if ((points[index]?.confidence || 0) < 0.25) return;
      const point = transform(points[index]);
      context.beginPath();
      context.arc(point.x, point.y, radius, 0, Math.PI * 2);
      context.fill();
    });
  };
  draw(spec.segments, spec.joints, estimated ? "rgba(255,211,78,.34)" : "rgba(217,255,86,.34)", 3, 4);
  draw(spec.focusSegments || spec.segments, spec.focusJoints || spec.joints, estimated ? "#ffd34e" : "#d9ff56", 5, 6);
  context.setLineDash([]);
}

function stopProcessedReview() {
  if (processedReviewTimer) clearTimeout(processedReviewTimer);
  processedReviewTimer = null;
  processedReviewPlay.textContent = processedReviewIndex >= (denseObservationEvidence?.frames?.length || 0) - 1 ? "重新播放" : "播放回放";
  processedReviewPlay.setAttribute("aria-pressed", "false");
}

function processedEventLabel(frameIndex) {
  if (!processedReviewIdentityConfirmed) return "可能的篮球位置 · 尚未确认";
  if (!processedReviewAction) return "完整动作";
  if (processedReviewAction.release_event_status === "UNVERIFIED_FALLBACK") return "动作回放 · 没看清球离手";
  const specCode = ["rear_view_context", "front_view_context"].includes(processedReviewAction.review_context_code)
    ? processedReviewAction.review_context_code
    : processedReviewAction.review_context_code === "moving_shot_context" ? "moving_shot_context" : "maintain";
  const spec = ui.evidenceSpec(specCode, processedReviewAction.shooting_side);
  const nearest = diagnosisEvents(processedReviewAction, spec).reduce((best, event) => !best || Math.abs(event.frame - frameIndex) < Math.abs(best.frame - frameIndex) ? event : best, null);
  return nearest && Math.abs(nearest.frame - frameIndex) <= Math.max(1, Number(denseObservationEvidence?.scan_stride) || 1) ? nearest.label : "连续分析";
}

function renderProcessedReviewFrame() {
  const frames = denseObservationEvidence?.frames || [];
  const frame = frames[processedReviewIndex];
  if (!frame?.image_data_url) return;
  const token = ++processedReviewToken;
  processedReviewSlider.value = String(processedReviewIndex);
  processedReviewPosition.textContent = `第 ${frame.frame_index + 1} 帧 · ${formatNumber(frame.timestamp, 2, "秒")}`;
  processedReviewEvent.textContent = processedEventLabel(frame.frame_index);
  const nearbyMoment = [...processedReviewJumps.querySelectorAll("[data-review-frame]")].find((button) => Math.abs(Number(button.dataset.reviewFrame) - frame.frame_index) <= Math.max(1, Number(denseObservationEvidence?.scan_stride) || 1));
  processedReviewGuide.textContent = `${ui.poseFrameNote(frame)}${nearbyMoment?.dataset.reviewGuide || "拖动进度或逐帧查看；有标记的时刻可以直接跳转。"}`;
  if (processedReviewCanvas.dataset.frame !== String(frame.frame_index) || processedReviewCanvas.dataset.frameSource !== frame.image_data_url) showEvidenceFrameNotice(processedReviewCanvas, frame, true);
  const image = new Image();
  image.onload = () => {
    if (token !== processedReviewToken) return;
    markEvidenceFrameLoaded(processedReviewCanvas, frame);
    processedReviewCanvas.width = image.naturalWidth;
    processedReviewCanvas.height = image.naturalHeight;
    const context = processedReviewCanvas.getContext("2d");
    context.drawImage(image, 0, 0);
    drawInspectorPose(context, frame.pose);
    const stride = Number(denseObservationEvidence?.scan_stride) || 1;
    const trail = frames.slice(0, processedReviewIndex + 1).map((item) => item.selected_ball_observation
      ? { frame_index: item.frame_index, center_x_px: item.center_x_px, center_y_px: item.center_y_px, estimated: false }
      : item.display_ball_estimate
        ? { frame_index: item.frame_index, ...item.display_ball_estimate, estimated: true }
        : null).filter((item) => item && Number.isFinite(item.center_x_px) && Number.isFinite(item.center_y_px));
    context.lineWidth = 4;
    context.lineCap = "round";
    for (let index = 1; index < trail.length; index += 1) {
      if (trail[index].frame_index - trail[index - 1].frame_index > stride) continue;
      const candidateOnly = !processedReviewIdentityConfirmed;
      context.strokeStyle = candidateOnly || trail[index].estimated || trail[index - 1].estimated ? "#ffd28a" : "#ff6332";
      context.setLineDash(candidateOnly || trail[index].estimated || trail[index - 1].estimated ? [8, 7] : []);
      context.beginPath();
      context.moveTo(trail[index - 1].center_x_px, trail[index - 1].center_y_px);
      context.lineTo(trail[index].center_x_px, trail[index].center_y_px);
      context.stroke();
    }
    context.setLineDash([]);
    const current = trail.at(-1);
    if (current?.frame_index === frame.frame_index) {
      context.fillStyle = !processedReviewIdentityConfirmed || current.estimated ? "#ffd28a" : "#d9ff56";
      context.beginPath();
      context.arc(current.center_x_px, current.center_y_px, 6, 0, Math.PI * 2);
      context.fill();
    }
  };
  image.onerror = () => { if (token === processedReviewToken) showEvidenceFrameNotice(processedReviewCanvas, frame); };
  image.src = frame.image_data_url;
}

function playProcessedReview() {
  if (processedReviewTimer) return stopProcessedReview();
  const frames = denseObservationEvidence?.frames || [];
  if (!frames.length) return;
  if (processedReviewIndex >= frames.length - 1) processedReviewIndex = 0;
  processedReviewPlay.textContent = "暂停回放";
  processedReviewPlay.setAttribute("aria-pressed", "true");
  const playbackRate = Number(processedReviewSpeed.value) || 0.5;
  const firstTime = frames[processedReviewIndex].timestamp;
  const startedAt = performance.now();
  const prefetch = ui.prefetchEvidenceFrames(frames, processedReviewIndex);
  const advance = () => {
    const time = firstTime + (performance.now() - startedAt) / 1000 * playbackRate;
    while (processedReviewIndex < frames.length - 1 && frames[processedReviewIndex + 1].timestamp <= time) processedReviewIndex++;
    prefetch(processedReviewIndex);
    renderProcessedReviewFrame();
    if (processedReviewIndex >= frames.length - 1) return stopProcessedReview();
    processedReviewTimer = setTimeout(advance, 33);
  };
  advance();
}

function selectProcessedReviewFrame(index) {
  const frames = denseObservationEvidence?.frames || [];
  if (!frames.length) return;
  stopProcessedReview();
  processedReviewIndex = Math.max(0, Math.min(index, frames.length - 1));
  renderProcessedReviewFrame();
}

function setupProcessedReviewJumps(action) {
  const frames = denseObservationEvidence?.frames || [];
  const releaseVerified = Boolean(
    processedReviewIdentityConfirmed
    && Number.isFinite(action?.release_frame)
    && action?.release_event_status !== "UNVERIFIED_FALLBACK"
  );
  const movingContext = action?.review_context_code === "moving_shot_context";
  const rearContext = ["rear_view_context", "front_view_context"].includes(action?.review_context_code);
  const collectionFrame = movingContext ? action?.moving_collection_start_frame : null;
  const rawMoments = [
    [collectionFrame, "收球 / 脚步", "看收球之后的连续脚步，以及身体如何衔接到最后下沉和起身。"],
    [rearContext ? null : action?.deepest_knee_bend?.frame_index, "最低点", "看膝髋是否完成下沉，以及篮球有没有提前停住或回落。"],
    [releaseVerified ? action?.release_frame : null, ui.releaseEventLabel(currentReport?.p_eye, action), "回看离手确认区间，以及腿部、上身和投篮臂是否连贯伸展。"],
    [Number.isFinite(action?.release_frame) ? action.release_frame + 6 : null, "随挥", "看投篮臂是否继续伸展，手腕是否保持，身体有没有过早收回。"],
    [rearContext ? null : action?.landing_observation?.landing_frame, "落地", "看双脚是否稳定回到地面，以及身体是否出现明显横移。"],
  ].filter(([frame, label]) => Number.isFinite(frame) && (!Number.isFinite(collectionFrame) || label === "收球 / 脚步" || frame >= collectionFrame)).sort((a, b) => a[0] - b[0]);
  const moments = [...rawMoments.reduce((groups, [frame, label, guide]) => {
    const current = groups.get(frame) || { frame, labels: [], guides: [] };
    current.labels.push(label);
    current.guides.push(guide);
    groups.set(frame, current);
    return groups;
  }, new Map()).values()];
  processedReviewJumps.innerHTML = moments.map(({ frame, labels, guides }) => `<button type="button" data-review-frame="${frame}" data-review-guide="${guides.join(" ")}">${labels.join(" / ")}<small>第 ${frame + 1} 帧</small></button>`).join("");
  processedReviewJumps.hidden = !moments.length;
  processedReviewJumps.querySelectorAll("[data-review-frame]").forEach((button) => button.addEventListener("click", () => {
    const targetFrame = Number(button.dataset.reviewFrame);
    const nearestIndex = frames.reduce((bestIndex, frame, index) => Math.abs(frame.frame_index - targetFrame) < Math.abs(frames[bestIndex].frame_index - targetFrame) ? index : bestIndex, 0);
    selectProcessedReviewFrame(nearestIndex);
  }));
  processedReviewGuide.textContent = moments.length ? "点一个关键时刻，看看这一段应该注意什么。" : "拖动进度或逐帧查看完整动作。";
}

function setupProcessedReview(evidence, action, identityConfirmed = true) {
  stopProcessedReview();
  const actionWithContext = action ? {
    ...action,
    moving_collection_start_frame: identityConfirmed ? ui.detectMovingShotCollectionStart(action, evidence?.frames) : null,
    pose_view_context: ui.detectPoseViewContext(action, evidence?.frames),
    release_track_consistency: ui.detectReleaseTrackReattachment(action, evidence?.frames),
  } : null;
  const reviewPlan = actionWithContext ? ui.coordinationV2Plan(actionWithContext, identityConfirmed) : null;
  processedReviewAction = actionWithContext ? {
    ...actionWithContext,
    review_context_code: reviewPlan.primary?.focusCode || reviewPlan.primary?.code || null,
  } : null;
  processedReviewIdentityConfirmed = identityConfirmed;
  processedReviewLegend.innerHTML = identityConfirmed
    ? '<span><i class="pose-dot"></i>身体动作</span><span><i class="ball-dot"></i>当前篮球</span><span><i class="observed-line"></i>直接看到的路线</span><span><i class="estimate-line"></i>短暂缺失的估计</span>'
    : '<span><i class="pose-dot"></i>身体动作</span><span><i class="candidate-dot"></i>可能的篮球位置</span><span><i class="estimate-line"></i>可能的移动路线</span>';
  processedReviewNote.textContent = identityConfirmed
    ? "篮球路线中的虚线标出短暂消失时的估计位置，只供回看，不用于计算球速或角度。身体上的虚线表示根据前后画面补出的关节位置。"
    : "篮球路线中的虚线连接可能的球位，只供回看，动作分析不使用这些球位。身体上的虚线表示根据前后画面补出的关节位置。";
  processedReviewIndex = 0;
  if (!evidence?.frames?.length) {
    processedReview.hidden = true;
    return;
  }
  processedReview.hidden = false;
  processedReview.open = true;
  processedReviewSlider.max = String(evidence.frames.length - 1);
  processedReviewSlider.value = "0";
  const selected = evidence.frames.filter((frame) => frame.selected_ball_observation).length;
  const estimated = evidence.frames.filter((frame) => frame.display_ball_estimate && !frame.selected_ball_observation).length;
  const estimatedPose = evidence.frames.filter((frame) => frame.pose?.pose_observation_type === "ESTIMATED_SHORT_GAP").length;
  const posed = evidence.frames.filter((frame) => frame.pose).length - estimatedPose;
  const ballLabel = identityConfirmed ? "已确认篮球" : "可能的篮球位置";
  processedReviewStats.innerHTML = `<span>标出了身体位置 <b>${posed}/${evidence.frames.length}</b> 帧</span>${estimatedPose ? `<span>另有 <b>${estimatedPose}</b> 帧身体位置由前后画面补出</span>` : ""}<span>${ballLabel} <b>${selected}</b> 帧</span>${estimated ? `<span>补出的球位 <b>${estimated}</b> 帧</span>` : ""}`;
  setupProcessedReviewJumps(processedReviewAction);
  renderProcessedReviewFrame();
}

function stopDiagnosisEvidence() {
  if (diagnosisEvidenceTimer) clearTimeout(diagnosisEvidenceTimer);
  diagnosisEvidenceTimer = null;
  const button = $("diagnosisEvidencePlay");
  if (button) { button.textContent = "播放证据"; button.setAttribute("aria-pressed", "false"); }
}

function renderDiagnosisEvidenceFrame(action) {
  const frame = diagnosisEvidenceFrames[diagnosisEvidenceIndex];
  const canvas = $("diagnosisEvidenceCanvas");
  if (!frame || !canvas) return;
  const token = String(Number(canvas.dataset.drawToken || 0) + 1);
  canvas.dataset.drawToken = token;
  const spec = ui.evidenceSpec(diagnosisCode, action?.shooting_side);
  const events = diagnosisEvents(action, spec);
  const nearest = events.reduce((best, event) => !best || Math.abs(event.frame - frame.frame_index) < Math.abs(best.frame - frame.frame_index) ? event : best, null);
  const eventLabel = nearest && Math.abs(nearest.frame - frame.frame_index) <= 1 ? nearest.label : "动作证据";
  const label = $("diagnosisEvidenceEvent");
  const position = $("diagnosisEvidencePosition");
  if (label) label.textContent = spec.ball && !analysisBallIdentityConfirmed ? `${eventLabel} · 可能的篮球位置` : eventLabel;
  if (position) position.textContent = `第 ${frame.frame_index + 1} 帧 · ${formatNumber(frame.timestamp, 2, "秒")}${frame.pose?.pose_observation_type === "ESTIMATED_SHORT_GAP" ? ` · ${ui.poseFrameNote(frame)}` : ""}`;
  if (canvas.dataset.frame !== String(frame.frame_index) || canvas.dataset.frameSource !== frame.image_data_url) showEvidenceFrameNotice(canvas, frame, true);
  const image = new Image();
  image.onload = () => {
    if (canvas.dataset.drawToken !== token) return;
    markEvidenceFrameLoaded(canvas, frame);
    const crop = resolvedCrop(diagnosisEvidenceCrop, image);
    canvas.width = 720;
    canvas.height = 450;
    const context = canvas.getContext("2d");
    context.drawImage(image, crop.x, crop.y, crop.width, crop.height, 0, 0, canvas.width, canvas.height);
    drawFocusedPose(context, frame.pose, spec, crop, canvas);
    const ballBox = frame.selected_ball_observation ? frame.bbox : frame.display_ball_estimate?.bbox;
    if (spec.ball && ballBox?.length === 4) {
      const [x1, y1, x2, y2] = ballBox;
      if ([x1, y1, x2, y2].every(Number.isFinite)) {
        const scaleX = canvas.width / crop.width;
        const scaleY = canvas.height / crop.height;
        context.fillStyle = frame.selected_ball_observation && analysisBallIdentityConfirmed ? "#f5e15f" : "#ffd28a";
        context.beginPath();
        context.arc(((x1 + x2) / 2 - crop.x) * scaleX, ((y1 + y2) / 2 - crop.y) * scaleY, 6, 0, Math.PI * 2);
        context.fill();
      }
    }
  };
  image.onerror = () => { if (canvas.dataset.drawToken === token) showEvidenceFrameNotice(canvas, frame); };
  image.src = frame.image_data_url;
}

function playDiagnosisEvidence(action) {
  if (diagnosisEvidenceTimer) return stopDiagnosisEvidence();
  if (!diagnosisEvidenceFrames.length) return;
  if (diagnosisEvidenceIndex >= diagnosisEvidenceFrames.length - 1) diagnosisEvidenceIndex = 0;
  const started = performance.now(), firstTime = diagnosisEvidenceFrames[diagnosisEvidenceIndex].timestamp;
  const prefetch = ui.prefetchEvidenceFrames(diagnosisEvidenceFrames, diagnosisEvidenceIndex);
  $("diagnosisEvidencePlay").textContent = "暂停";
  $("diagnosisEvidencePlay").setAttribute("aria-pressed", "true");
  const advance = () => {
    const time = firstTime + (performance.now() - started) / 1000 * 0.5;
    while (diagnosisEvidenceIndex < diagnosisEvidenceFrames.length - 1 && diagnosisEvidenceFrames[diagnosisEvidenceIndex + 1].timestamp <= time) diagnosisEvidenceIndex++;
    prefetch(diagnosisEvidenceIndex);
    renderDiagnosisEvidenceFrame(action);
    if (diagnosisEvidenceIndex >= diagnosisEvidenceFrames.length - 1) return stopDiagnosisEvidence();
    diagnosisEvidenceTimer = setTimeout(advance, 33);
  };
  advance();
}

function setupDiagnosisEvidence(action, plan) {
  stopDiagnosisEvidence();
  const player = $("diagnosisEvidencePlayer");
  const allFrames = denseObservationEvidence?.frames || [];
  const center = plan.primary?.frameIndex ?? action?.release_frame;
  const radius = Math.max(10, Math.round((Number(denseObservationEvidence?.fps) || 30) * 0.45));
  const start = plan.primary?.startFrame;
  const end = plan.primary?.endFrame;
  diagnosisEvidenceFrames = Number.isFinite(start) && Number.isFinite(end)
    ? allFrames.filter((frame) => frame.frame_index >= start && frame.frame_index <= end && frame.image_data_url)
    : Number.isFinite(center) ? allFrames.filter((frame) => Math.abs(frame.frame_index - center) <= radius && frame.image_data_url) : [];
  if (!player || !diagnosisEvidenceFrames.length) return;
  const spec = ui.evidenceSpec(diagnosisCode, action?.shooting_side);
  diagnosisEvidenceCrop = ui.evidenceCrop(diagnosisEvidenceFrames, spec);
  diagnosisEvidenceIndex = Math.max(0, diagnosisEvidenceFrames.findIndex((frame) => frame.frame_index >= center));
  player.innerHTML = `
    <div class="evidence-stage"><canvas id="diagnosisEvidenceCanvas" aria-label="投篮动作与关节位置"></canvas><span id="diagnosisEvidenceEvent" class="evidence-event">动作证据</span><span class="evidence-focus">回看重点：${spec.title}</span></div>
    <div class="evidence-caption"><span id="diagnosisEvidencePosition">第 — 帧</span><div class="evidence-controls"><span class="playback-rate-note">0.5× 慢放</span><button id="diagnosisEvidencePrevious" type="button" aria-label="上一证据帧">上一帧</button><button id="diagnosisEvidencePlay" type="button" aria-pressed="false">播放证据</button><button id="diagnosisEvidenceNext" type="button" aria-label="下一证据帧">下一帧</button></div></div>`;
  $("diagnosisEvidencePrevious").addEventListener("click", () => { stopDiagnosisEvidence(); diagnosisEvidenceIndex = Math.max(0, diagnosisEvidenceIndex - 1); renderDiagnosisEvidenceFrame(action); });
  $("diagnosisEvidenceNext").addEventListener("click", () => { stopDiagnosisEvidence(); diagnosisEvidenceIndex = Math.min(diagnosisEvidenceFrames.length - 1, diagnosisEvidenceIndex + 1); renderDiagnosisEvidenceFrame(action); });
  $("diagnosisEvidencePlay").addEventListener("click", () => playDiagnosisEvidence(action));
  renderDiagnosisEvidenceFrame(action);
}

function renderFlightSummary(report) {
  const identityConfirmed = ui.ballIdentityStatus(report.p_eye, report.action_sequence) === "CONFIRMED";
  if (report.action_sequence?.status !== "AVAILABLE") {
    const candidates = (report.dense_ball_observations?.frames || []).filter((frame) => frame.selected_ball_observation).length;
    flightStatus.className = "status warn";
    flightStatus.textContent = "球路还没看清";
    flightSummary.innerHTML = `<div class="flight-stat"><strong>${candidates ? `在 ${candidates} 帧画面中找到可能的篮球位置` : "没有连续找到篮球"}</strong><span>这段视频没有确认完整投篮和离手时刻，因此这些位置只供回看，不连成投篮球路。</span></div>`;
    return;
  }
  if (report.action_sequence?.release_event_status === "UNVERIFIED_FALLBACK") {
    const observed = (report.dense_ball_observations?.frames || []).filter((frame) => frame.selected_ball_observation).length;
    flightStatus.className = "status warn";
    flightStatus.textContent = "没看清离手时刻";
    flightSummary.innerHTML = `<div class="flight-stat"><strong>${identityConfirmed ? `确认了 ${observed} 帧篮球位置` : `在 ${observed} 帧画面中找到可能的篮球位置`}</strong><span>因为不知道球在哪一帧真正离手，这些点只供回看，暂时不连成投篮球路。</span></div>`;
    return;
  }
  if (!identityConfirmed) {
    const candidates = (report.dense_ball_observations?.frames || []).filter((frame) => frame.selected_ball_observation).length;
    flightStatus.className = "status warn";
    flightStatus.textContent = "还没确认是同一个球";
    flightSummary.innerHTML = `<div class="flight-stat"><strong>${candidates ? `在 ${candidates} 帧画面中找到可能的篮球位置` : "没有连续找到篮球"}</strong><span>这些位置还不能确认连续属于本次投篮，因此不连成球路，也不用于速度或角度。</span></div>`;
    return;
  }
  const track = report.ball_track_evidence;
  const measurement = report.release_measurement;
  const quality = report.ball_trajectory_quality;
  const allFrames = report.dense_ball_observations?.frames || [];
  const releaseFrame = Number(report.action_sequence?.release_frame);
  const selectedCount = allFrames.filter((frame) => frame.selected_ball_observation).length;
  const estimatedCount = allFrames.filter((frame) => frame.display_ball_estimate).length;
  const postReleaseSelectedCount = allFrames.filter((frame) => frame.frame_index > releaseFrame && frame.selected_ball_observation).length;
  const postReleaseEstimatedCount = allFrames.filter((frame) => frame.frame_index > releaseFrame && frame.display_ball_estimate && !frame.selected_ball_observation).length;
  const visibleCount = allFrames.filter((frame) => frame.selected_ball_observation || frame.display_ball_estimate).length;
  const shotBallVisible = ui.analysisSummary(measurement, track, quality).trajectoryReady;
  flightStatus.className = `status ${quality?.flight_trajectory_ready ? "ok" : "warn"}`;
  flightStatus.textContent = quality?.flight_trajectory_ready
    ? "路线较完整"
    : shotBallVisible ? "只看到部分篮球" : "球路还没看清";
  const summary = quality?.flight_trajectory_ready
    ? "出手后的篮球位置比较连续，可以画出路线。速度和角度只有在测量条件足够时才会显示。"
    : shotBallVisible ? "可以回看找到的篮球位置，但中间缺失较多，暂时不能用来判断速度或角度。"
      : visibleCount ? "找到的篮球不在这次出手附近，所以没有把它画成投篮球路。"
        : "这段视频没有找到可用的篮球位置，但身体动作仍然可以分析。";
  const countLabel = identityConfirmed
    ? `离手后确认 ${postReleaseSelectedCount} 帧（整段 ${selectedCount} 帧）`
    : `离手后找到 ${postReleaseSelectedCount} 帧可能位置（尚未确认）`;
  const estimateLabel = postReleaseEstimatedCount ? `，离手后补位 ${postReleaseEstimatedCount} 帧` : estimatedCount ? `，整段补位 ${estimatedCount} 帧` : "";
  flightSummary.innerHTML = `<div class="flight-stat"><strong>${countLabel}${estimateLabel}</strong><span>${summary}</span></div>`;
}

function uniqueObservations(evidence) {
  return (evidence?.frames || []).filter((frame) => Array.isArray(frame.detections) && frame.detections.length === 1).map((frame) => ({ ...frame, detection: frame.detections[0] })).filter((frame) => Number.isFinite(frame.detection.center_x_px) && Number.isFinite(frame.detection.center_y_px));
}

async function captureObservationFrame(evidence, targetFrame) {
  const source = (evidence?.frames || [])
    .filter((frame) => frame.image_data_url)
    .reduce((best, frame) => !best || Math.abs(frame.frame_index - targetFrame) < Math.abs(best.frame_index - targetFrame) ? frame : best, null);
  if (!source) return null;
  const image = new Image();
  image.src = source.image_data_url;
  try { await image.decode(); } catch { return null; }
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.getContext("2d").drawImage(image, 0, 0);
  return canvas;
}

async function renderFlightVisualization(report) {
  trajectoryLegend.hidden = true;
  const identityConfirmed = ui.ballIdentityStatus(report.p_eye, report.action_sequence) === "CONFIRMED";
  if (report.action_sequence?.status !== "AVAILABLE") {
    flightVisualization.innerHTML = `<div class="empty-state">没有确认到完整投篮和离手时刻，因此不绘制投篮球路；可在完整回放中查看可能的篮球位置。</div>`;
    return;
  }
  if (report.action_sequence?.release_event_status === "UNVERIFIED_FALLBACK") {
    flightVisualization.innerHTML = `<div class="empty-state">没有看清球在哪一帧离手，所以暂时不画本次投篮的球路。可以在逐帧回看中查看已经找到的篮球位置。</div>`;
    return;
  }
  const evidence = report.dense_ball_observations;
  const quality = report.ball_trajectory_quality;
  if (!identityConfirmed) {
    flightVisualization.innerHTML = `<div class="empty-state">系统找到了一些可能的篮球位置，但不能确认它们始终属于这次投篮，因此暂时不画球路。</div>`;
    return;
  }
  const observations = (evidence?.frames || []).map((frame) => frame.selected_ball_observation
    ? { ...frame, estimated: false }
    : frame.display_ball_estimate
      ? { ...frame, center_x_px: frame.display_ball_estimate.center_x_px, center_y_px: frame.display_ball_estimate.center_y_px, estimated: true }
      : null).filter(Boolean);
  if (!observations.length) {
    flightVisualization.innerHTML = `<div class="empty-state">篮球位置不足，暂时无法绘制球路。</div>`;
    return;
  }
  if (!ui.analysisSummary(report.release_measurement, report.ball_track_evidence, quality).trajectoryReady) {
    flightVisualization.innerHTML = `<div class="empty-state">只在出手动作前后以外的画面里看到了篮球，因此没有形成这次投篮的球路。持球位置仍可在逐帧回看中查看。</div>`;
    return;
  }
  const releaseFrame = (report.frames || []).find((frame) => frame.key === "release");
  const canvas = await captureObservationFrame(evidence, releaseFrame?.frame_index ?? observations[0].frame_index);
  if (!canvas) {
    flightVisualization.innerHTML = `<div class="empty-state">已找到球位，但回看底图暂时无法加载；可在下方逐帧回看中查看球的位置。</div>`;
    return;
  }
  const context = canvas.getContext("2d");
  const releaseIndex = Number(report.action_sequence?.release_frame);
  const stride = Number(evidence?.scan_stride) || 1;
  const maxGap = Math.max(2, Math.round((Number(evidence?.fps) || 30) * 0.4));
  for (let index = 1; index < observations.length; index += 1) {
    const previous = observations[index - 1];
    const current = observations[index];
    const gap = current.frame_index - previous.frame_index;
    if (gap > maxGap) continue;
    const heldSegment = current.frame_index <= releaseIndex;
    context.strokeStyle = gap > stride ? "#d8dbe0" : current.estimated || previous.estimated ? "#ffd28a" : heldSegment ? "#34d399" : "#38bdf8";
    context.lineWidth = heldSegment ? 2.5 : 4;
    context.setLineDash(gap > stride ? [4, 9] : current.estimated || previous.estimated ? [8, 6] : []);
    context.beginPath();
    context.moveTo(previous.center_x_px, previous.center_y_px);
    context.lineTo(current.center_x_px, current.center_y_px);
    context.stroke();
  }
  context.setLineDash([]);
  observations.forEach((frame, index) => {
    const beforeGap = index === 0 || frame.frame_index - observations[index - 1].frame_index > stride;
    const afterGap = index === observations.length - 1 || observations[index + 1].frame_index - frame.frame_index > stride;
    if (!beforeGap && !afterGap) return;
    context.fillStyle = frame.estimated ? "#ffd28a" : frame.frame_index <= releaseIndex ? "#34d399" : "#38bdf8";
    context.beginPath();
    context.arc(frame.center_x_px, frame.center_y_px, 5, 0, Math.PI * 2);
    context.fill();
  });
  const fit = ui.fitFlightCurve(evidence?.frames, quality, report.action_sequence?.release_frame);
  if (fit) {
    context.strokeStyle = "#ff6332";
    context.lineWidth = fit.qualified ? 6 : 4;
    context.setLineDash(fit.qualified ? [] : [11, 8]);
    context.beginPath();
    fit.points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y));
    context.stroke();
    context.setLineDash([]);
  }
  const fitNote = fit ? (fit.qualified ? "橙线是根据连续看到的篮球位置画出的路线。" : "橙色虚线只用于帮助查看运动方向，不能用来计算速度或角度。") : "篮球位置还不够连续，只显示已经找到的部分。";
  flightVisualization.innerHTML = `<img src="${canvas.toDataURL("image/jpeg", 0.9)}" alt="离手前持球移动、离手后篮球路线和缺失位置" /><p class="flight-curve-note">${fitNote} 绿色细线是离手前的持球移动，蓝线是离手后直接看到的篮球，黄色虚线是短暂缺失时的补位，灰色点线表示中间缺帧。</p>`;
  trajectoryLegend.hidden = false;
}

function frameMeta(frame) {
  return `${Number(frame.time || 0).toFixed(2)} 秒 · 第 ${Number.isFinite(frame.frame_index) ? frame.frame_index + 1 : "—"} 帧`;
}

function poseSummary(frame) {
  const metrics = frame.pose?.metrics;
  if (!metrics) return "未检测到骨架";
  const parts = [`可见关键点 ${metrics.visible_keypoints ?? 0}/17`];
  if (metrics.shooting_elbow_angle != null) parts.push(`肘角 ${metrics.shooting_elbow_angle}°`);
  if (metrics.min_knee_angle != null) parts.push(`膝角 ${metrics.min_knee_angle}°`);
  return parts.join(" · ");
}

function renderFrames(frames) {
  renderedFrames = frames || [];
  if (!renderedFrames.length) {
    framesGrid.innerHTML = `<div class="empty-state">暂无动作关键帧</div>`;
    return;
  }
  activeFrameIndex = Math.min(Math.max(activeFrameIndex, 0), renderedFrames.length - 1);
  const active = renderedFrames[activeFrameIndex];
  framesGrid.innerHTML = `
    <div class="frame-viewer"><button class="main-frame" type="button" aria-label="查看${active.label}关键帧大图"><img src="${active.dataUrl}" alt="${active.label}关键帧" /></button><div class="main-frame-info"><div><strong>${active.label}</strong><small>${frameMeta(active)}</small></div><span>${poseSummary(active)}</span></div></div>
    <div class="frame-strip">${renderedFrames.map((frame, index) => `<button class="frame-thumb ${index === activeFrameIndex ? "active" : ""}" type="button" data-frame-index="${index}"><img src="${frame.dataUrl}" alt="${frame.label}缩略图" /><span>${frame.label}</span><small>${Number(frame.time || 0).toFixed(2)} 秒</small></button>`).join("")}</div>`;
  framesGrid.querySelector(".main-frame")?.addEventListener("click", () => openImageModal(active.dataUrl));
  framesGrid.querySelectorAll("[data-frame-index]").forEach((button) => button.addEventListener("click", () => { activeFrameIndex = Number(button.dataset.frameIndex); renderFrames(renderedFrames); }));
}

function renderMetrics(metrics, action) {
  const relatedTitles = {
    early_arm_drop: ["随挥保持", "出手帧肘角"],
    screen_horizontal_motion: ["蓄力到出手", "球离手和身体最高点"],
    chain_timing: ["腿部和投篮臂的先后顺序", "腿部和投篮臂的伸展幅度", "下沉最低点"],
    apex_timing: ["球离手和身体最高点", "动作过程"],
    torso_change: ["上身姿态变化", "上身倾斜"],
    early_ball_set: ["动作过程", "下沉最低点", "蓄力到出手"],
    late_ball_lift: ["动作过程", "腿部和投篮臂的伸展幅度", "蓄力到出手"],
    pre_release_pause: ["动作过程", "腿部和投篮臂的先后顺序", "腿部和投篮臂的伸展幅度"],
    ball_behind_head: ["蓄力到出手", "球离手时与手腕的距离"],
    ball_path_detour: ["蓄力到出手", "球离手时与手腕的距离"],
    incomplete_arm_extension: ["随挥保持", "出手帧肘角"],
    loading_torso_lean: ["上身姿态变化", "上身倾斜"],
    post_release_drift: ["球离手和身体最高点"],
    moving_shot_context: ["动作过程"],
    rear_view_context: ["动作过程"],
    front_view_context: ["动作过程"],
    maintain: ["动作过程", "腿部和投篮臂的先后顺序", "球离手和身体最高点", "随挥保持"],
  };
  const titles = relatedTitles[diagnosisCode] || relatedTitles.maintain;
  const allowed = (metrics || []).filter((metric) => titles.includes(metric.title)).map(metric => metric.title === "动作过程" && action?.phases?.length
    ? { ...metric, detail: action.phases.map(phase => `${ui.actionPhaseLabel(phase)} ${phase.start_frame + 1}–${phase.end_frame + 1} 帧`).join("；") } : metric);
  metricsList.innerHTML = allowed.length ? allowed.map((metric) => `<div class="metric-item relevant"><div><strong>${metric.title}</strong><small>${metric.detail}</small></div>${statusLabel(metric.state, metric.title === "动作过程" ? "回看动作顺序" : metric.label)}</div>`).join("") : `<div class="empty-state compact">这条观察没有更多能测准的数值。</div>`;
}

function intervalText(interval, digits, unit) {
  return Array.isArray(interval) && interval.length === 2 ? `${Number(interval[0]).toFixed(digits)}–${Number(interval[1]).toFixed(digits)} ${unit}` : "未提供";
}

function renderMeasurementEvidence(measurement, quality, action) {
  if (!measurement) {
    releaseFusionEvidence.innerHTML = `<div class="empty-state compact">这次没有可显示的测量结果。</div>`;
    return;
  }
  const state = measurement.release_state;
  const trusted = quality?.flight_trajectory_ready ? measurement.trusted_flight : null;
  const epoch = state?.release_epoch;
  const uncertainty = state?.uncertainty || {};
  releaseFusionEvidence.innerHTML = `<div class="evidence-grid">
    <div><span>有效观测数</span><strong>${trusted?.point_count ?? measurement.evidence?.trusted_window_point_count ?? "未提供"}</strong></div>
    <div><span>Flight Support（飞行支持）</span><strong>${trusted?.temporal_span_ms != null ? `${(trusted.temporal_span_ms / 1000).toFixed(3)} 秒` : "未提供"}</strong></div>
    <div><span>TrustedFlight（可信飞行段）</span><strong>${trusted ? `第 ${trusted.start_frame}–${trusted.end_frame} 帧` : "未形成"}</strong></div>
    <div><span>离手时刻</span><strong>${escapeReportHtml(ui.releaseFrameRange(action, analysisBallIdentityConfirmed))}</strong></div>
    <div><span>速度估计范围</span><strong>${trusted ? intervalText(uncertainty.speed_interval_mps, 2, "m/s（米/秒）") : "暂时不能准确计算"}</strong></div>
    <div><span>角度估计范围</span><strong>${trusted ? intervalText(uncertainty.elevation_angle_interval_deg, 1, "°") : "暂时不能准确计算"}</strong></div>
  </div>`;
}

function renderBallTrackEvidence(evidence, measurement) {
  if (!evidence) {
    ballTrackEvidence.innerHTML = "";
    return;
  }
  const status = ui.trackStatus(evidence, measurement);
  const trusted = measurement?.trusted_flight;
  const epoch = measurement?.release_state?.release_epoch;
  const timeline = (evidence.frames || []).map((frame) => {
    const inTrusted = trusted && frame.frame_index >= trusted.start_frame && frame.frame_index <= trusted.end_frame;
    const inEpoch = Number.isFinite(epoch?.lower_time_s) && Number.isFinite(epoch?.upper_time_s)
      && frame.time_s >= epoch.lower_time_s && frame.time_s <= epoch.upper_time_s;
    return `<i class="track-tick ${frame.detections?.length ? "observed" : "missing"} ${inTrusted ? "trusted" : ""} ${inEpoch ? "epoch" : ""}" title="第 ${frame.frame_index + 1} 帧"></i>`;
  }).join("");
  ballTrackEvidence.innerHTML = `<div class="track-evidence"><div><strong>连续飞行观测</strong>${statusLabel(status.state, status.label)}</div><p>${status.text}</p><div class="track-timeline">${timeline}</div><small>${evidence.requested_frame_count ?? 0} 个采集帧 · ${evidence.detection_frame_count ?? 0} 个检出帧 · ${evidence.missing_frame_count ?? 0} 个缺失帧</small></div>`;
}

function inspectorToggles() {
  return Object.fromEntries([...document.querySelectorAll("[data-overlay]")].map((input) => [input.dataset.overlay, input.checked]));
}

function drawCandidateBoxes(context, candidates, color, label) {
  context.font = "14px sans-serif";
  context.lineWidth = 2;
  candidates.forEach((candidate) => {
    const [x1, y1, x2, y2] = candidate.bbox || [];
    if (![x1, y1, x2, y2].every(Number.isFinite)) return;
    context.strokeStyle = color;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.fillStyle = color;
    context.fillText(`${label} ${Number(candidate.confidence || 0).toFixed(2)}`, x1, Math.max(16, y1 - 5));
  });
}

function drawInspectorPose(context, pose) {
  const points = pose?.keypoints || [];
  const estimated = pose?.pose_observation_type === "ESTIMATED_SHORT_GAP";
  context.strokeStyle = estimated ? "#ffd34e" : "#34d399";
  context.setLineDash(estimated ? [6, 5] : []);
  context.lineWidth = 2;
  inspectorSkeleton.forEach(([a, b]) => {
    if ((points[a]?.confidence || 0) < 0.25 || (points[b]?.confidence || 0) < 0.25) return;
    context.beginPath();
    context.moveTo(points[a].x, points[a].y);
    context.lineTo(points[b].x, points[b].y);
    context.stroke();
  });
  context.setLineDash([]);
}

function frameStatusRow(label, value, state = "neutral") {
  return `<div><span>${label}</span>${statusLabel(state, value)}</div>`;
}

function timelineClass(frame) {
  const general = frame.general_ball_status;
  const release = frame.release_ball_status;
  const base = general === "MULTIPLE" || release === "MULTIPLE" ? "multiple" : general === "DETECTED" || release === "DETECTED" ? "detected" : "missing";
  return `${base} ${frame.trusted_flight_membership ? "trusted" : ""} ${frame.release_epoch_membership ? "epoch" : ""}`;
}

function timelineLabel(frame) {
  const multiple = frame.general_ball_status === "MULTIPLE" || frame.release_ball_status === "MULTIPLE";
  const detected = frame.general_ball_status === "DETECTED" || frame.release_ball_status === "DETECTED";
  const parts = [`第 ${frame.frame_index + 1} 帧`, multiple ? "找到多个可能的篮球位置" : detected ? "找到可能的篮球位置" : "没有找到篮球"];
  if (frame.trusted_flight_membership) parts.push("属于可信飞行段");
  if (frame.release_epoch_membership) parts.push("属于出手区间");
  return parts.join("，");
}

function renderObservationTimeline() {
  const frames = denseObservationEvidence?.frames || [];
  observationTimeline.innerHTML = frames.map((frame, index) => `<button type="button" class="${timelineClass(frame)} ${index === observationFrameIndex ? "active" : ""}" data-observation-index="${index}" aria-label="${timelineLabel(frame)}" aria-current="${index === observationFrameIndex ? "true" : "false"}" title="第 ${frame.frame_index + 1} 帧 · General Ball（通用篮球）${frame.general_ball_status} · Release Ball（出手篮球）${frame.release_ball_status}"></button>`).join("");
  observationTimeline.querySelectorAll("[data-observation-index]").forEach((button) => button.addEventListener("click", () => { stopObservationPlayback(); selectObservationFrame(Number(button.dataset.observationIndex)); }));
}

async function renderObservationFrame() {
  const frames = denseObservationEvidence?.frames || [];
  const frame = frames[observationFrameIndex];
  if (!frame) return;
  const token = ++observationRenderToken;
  observationFrameSlider.value = String(observationFrameIndex);
  observationFramePosition.textContent = `Frame（帧）${frame.frame_index + 1} / ${denseObservationEvidence.total_frame_count} · ${formatNumber(frame.timestamp, 3, "秒")}`;
  previousObservationFrame.disabled = observationFrameIndex <= 0;
  nextObservationFrame.disabled = observationFrameIndex >= frames.length - 1;
  const generalState = frame.general_ball_status === "DETECTED" ? "ok" : "warn";
  const releaseState = frame.release_ball_status === "DETECTED" ? "ok" : "warn";
  observationFrameStatus.innerHTML = [
    frameStatusRow("General Ball（通用篮球）", frame.general_ball_status, generalState),
    frameStatusRow("Release Ball（出手篮球）", frame.release_ball_status, releaseState),
    frameStatusRow("Selected observation（选中观测）", frame.selected_ball_observation ? "YES（是）" : "NO（否）", frame.selected_ball_observation ? "ok" : "neutral"),
    frameStatusRow("Track membership（轨迹成员）", frame.track_membership ? "YES（是）" : "NO（否）", frame.track_membership ? "ok" : "neutral"),
    frameStatusRow("Human-ball state（人球状态）", frame.human_ball_state?.status || "UNAVAILABLE（不可用）", "neutral"),
    frameStatusRow("TrustedFlight（可信飞行段）", frame.trusted_flight_membership ? "YES（是）" : "NO（否）", frame.trusted_flight_membership ? "ok" : "neutral"),
    frameStatusRow("ReleaseEpoch（出手时刻区间）", frame.release_epoch_membership ? "YES（是）" : "NO（否）", frame.release_epoch_membership ? "ok" : "neutral"),
  ].join("");
  observationFrameRaw.textContent = JSON.stringify({ confidence: frame.confidence, bbox: frame.bbox, center_x_px: frame.center_x_px, center_y_px: frame.center_y_px, general_ball_candidates: frame.general_ball_candidates, release_ball_candidates: frame.release_ball_candidates, timestamp_source: frame.timestamp_source }, null, 2);
  renderObservationTimeline();
  if (observationFrameCanvas.dataset.frame !== String(frame.frame_index) || observationFrameCanvas.dataset.frameSource !== frame.image_data_url) showEvidenceFrameNotice(observationFrameCanvas, frame, true);
  const image = new Image();
  image.onload = () => {
    if (token !== observationRenderToken) return;
    markEvidenceFrameLoaded(observationFrameCanvas, frame);
    observationFrameCanvas.width = image.naturalWidth;
    observationFrameCanvas.height = image.naturalHeight;
    const context = observationFrameCanvas.getContext("2d");
    context.drawImage(image, 0, 0);
    const toggles = inspectorToggles();
    if (toggles.pose) drawInspectorPose(context, frame.pose);
    if (toggles.general) drawCandidateBoxes(context, frame.general_ball_candidates || [], "#38bdf8", "General（通用）");
    if (toggles.release) drawCandidateBoxes(context, frame.release_ball_candidates || [], "#22c55e", "Release（出手）");
    if (toggles.selected && frame.selected_ball_observation) {
      const [x1, y1, x2, y2] = frame.bbox || [];
      context.strokeStyle = "#facc15";
      context.lineWidth = 4;
      if ([x1, y1, x2, y2].every(Number.isFinite)) context.strokeRect(x1, y1, x2 - x1, y2 - y1);
      context.fillStyle = "#facc15";
      context.beginPath();
      context.arc(frame.center_x_px, frame.center_y_px, 5, 0, Math.PI * 2);
      context.fill();
    }
    if (toggles.trusted && frame.trusted_flight_membership) {
      context.strokeStyle = "#f97316";
      context.lineWidth = 8;
      context.strokeRect(4, 4, observationFrameCanvas.width - 8, observationFrameCanvas.height - 8);
    }
    if (toggles.epoch && frame.release_epoch_membership) {
      context.strokeStyle = "#a855f7";
      context.lineWidth = 5;
      context.strokeRect(12, 12, observationFrameCanvas.width - 24, observationFrameCanvas.height - 24);
    }
  };
  image.onerror = () => { if (token === observationRenderToken) showEvidenceFrameNotice(observationFrameCanvas, frame); };
  image.src = frame.image_data_url;
}

function selectObservationFrame(index) {
  const frames = denseObservationEvidence?.frames || [];
  observationFrameIndex = Math.min(Math.max(index, 0), Math.max(frames.length - 1, 0));
  renderObservationFrame();
}

function jumpToAnalyzedFrame(frameIndex) {
  const frames = denseObservationEvidence?.frames || [];
  if (!frames.length) return;
  stopObservationPlayback();
  const exact = frames.findIndex((frame) => frame.frame_index === frameIndex);
  const nearest = exact >= 0 ? exact : frames.reduce((best, frame, index) => Math.abs(frame.frame_index - frameIndex) < Math.abs(frames[best].frame_index - frameIndex) ? index : best, 0);
  frameInspector.open = true;
  selectObservationFrame(nearest);
  frameInspector.scrollIntoView({ behavior: "smooth", block: "start" });
}

function stopObservationPlayback() {
  if (observationPlaybackTimer) clearTimeout(observationPlaybackTimer);
  observationPlaybackTimer = null;
  playObservationFrames.textContent = "联播分析帧";
  playObservationFrames.setAttribute("aria-pressed", "false");
}

function playNextObservationFrame() {
  const frames = denseObservationEvidence?.frames || [];
  if (observationFrameIndex >= frames.length - 1) return stopObservationPlayback();
  selectObservationFrame(observationFrameIndex + 1);
  const reviewFps = Math.min(Number(denseObservationEvidence?.fps) || 10, 12);
  observationPlaybackTimer = setTimeout(playNextObservationFrame, 1000 / reviewFps);
}

function toggleObservationPlayback() {
  if (observationPlaybackTimer) return stopObservationPlayback();
  const frames = denseObservationEvidence?.frames || [];
  if (!frames.length) return;
  if (observationFrameIndex >= frames.length - 1) selectObservationFrame(0);
  playObservationFrames.textContent = "暂停联播";
  playObservationFrames.setAttribute("aria-pressed", "true");
  observationPlaybackTimer = setTimeout(playNextObservationFrame, 100);
}

function setupFrameInspector(evidence) {
  stopObservationPlayback();
  denseObservationEvidence = evidence;
  observationFrameIndex = 0;
  if (!evidence?.frames?.length) {
    frameInspector.hidden = true;
    return;
  }
  frameInspector.hidden = false;
  denseObservationSummary.innerHTML = [
    ["Total frames（总帧数）", evidence.total_frame_count],
    ["Scanned frames（扫描帧数）", evidence.scanned_frame_count],
    ["General Ball（通用篮球）检出帧", evidence.general_ball_detected_frame_count],
    ["Release Ball（出手篮球）检出帧", evidence.release_ball_detected_frame_count],
    ["Unique selected（唯一选中观测）", evidence.unique_selected_observation_count],
    ["Missing（缺失帧）", evidence.missing_frame_count],
  ].map(([label, value]) => `<div><span>${label}</span><strong>${value ?? "—"}</strong></div>`).join("");
  observationFrameSlider.max = String(evidence.frames.length - 1);
  observationFrameSlider.value = "0";
  renderObservationFrame();
}

function renderDeveloperDetails(report) {
  const evidence = report.release_ball_evidence;
  const eye = report.p_eye;
  const eyeFailed = eye?.status === "ERROR_FALLBACK_TO_LEGACY_EYE";
  releaseBallEvidence.innerHTML = `<div class="developer-grid">
    <div><span>Eye（眼睛）</span><strong>${eye?.method || evidence?.detector_type || "legacy"}</strong></div>
    <div><span>Eye status（眼睛状态）</span><strong>${eye?.status || evidence?.status || "unknown"}</strong></div>
    <div><span>A2 qualification（最终资格）</span><strong>${eye?.qualification?.status || "—"}</strong></div>
    <div><span>离手确认区间（原始帧索引）</span><strong>${Array.isArray(eye?.release_epoch_frames) ? eye.release_epoch_frames.join("～") : "—"}</strong></div>
    <div><span>Strict release（确认上界帧）</span><strong>${eye?.strict_release_frame ?? "—"}</strong></div>
    <div><span>Validation（验证状态）</span><strong>${eyeFailed ? "P-EYE 运行失败；当前为旧版 fallback" : eye ? "开发候选，尚未独立验证" : "旧版"}</strong></div>
  </div>`;
  rawDeveloperDetails.textContent = JSON.stringify({ analysis_provenance: report.analysis_provenance, p_eye: report.p_eye, action_sequence: report.action_sequence, release_measurement: report.release_measurement, release_fusion: report.release_fusion, release_ball_evidence: report.release_ball_evidence, ball_track_evidence: report.ball_track_evidence, dense_ball_observation_summary: report.dense_ball_observations ? { ...report.dense_ball_observations, frames: `[${report.dense_ball_observations.frames?.length || 0} frame observations（逐帧观测）]` } : null }, null, 2);
}

function waitForMetadata(video) {
  return new Promise((resolve, reject) => {
    if (Number.isFinite(video.duration) && video.videoWidth > 0) return resolve();
    const timeout = setTimeout(() => reject(new Error("浏览器无法读取视频信息，请尝试 H.264 MP4 视频。")), 8000);
    video.onloadedmetadata = () => { clearTimeout(timeout); resolve(); };
    video.onerror = () => { clearTimeout(timeout); reject(new Error("浏览器无法播放该视频格式。")); };
  });
}

function seekVideo(video, time) {
  return new Promise((resolve) => {
    const onSeeked = () => { video.removeEventListener("seeked", onSeeked); resolve(); };
    video.addEventListener("seeked", onSeeked);
    video.currentTime = Math.min(Math.max(Number(time) || 0, 0), video.duration || 0);
  });
}

function openImageModal(src) {
  imageModalImg.src = src;
  imageModal.classList.add("open");
  imageModal.setAttribute("aria-hidden", "false");
}

function closeImageModal() {
  imageModal.classList.remove("open");
  imageModal.setAttribute("aria-hidden", "true");
  imageModalImg.removeAttribute("src");
}

function escapeReportHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[character]));
}

function reportEvidenceFrames(primary) {
  const frames = (denseObservationEvidence?.frames || []).filter((frame) => frame.image_data_url);
  if (!frames.length || !primary) return [];
  const start = primary.startFrame ?? primary.frameIndex ?? currentActionForPlan?.release_frame;
  const end = primary.endFrame ?? primary.frameIndex ?? start;
  const targets = [...new Set([start, Math.round((start + end) / 2), end].filter(Number.isFinite))];
  const selected = [];
  for (const target of targets) {
    const frame = frames.reduce((best, item) => !best || Math.abs(item.frame_index - target) < Math.abs(best.frame_index - target) ? item : best, null);
    if (frame && !selected.some((item) => item.frame_index === frame.frame_index)) selected.push(frame);
  }
  return selected;
}

function reportTrajectory() {
  if (!analysisBallIdentityConfirmed) return null;
  const image = flightVisualization.querySelector("img");
  if (!image?.src?.startsWith("data:image/")) return null;
  return {
    imageDataUrl: image.src,
    status: flightStatus.textContent.trim(),
    count: flightSummary.querySelector("strong")?.textContent.trim() || "",
    summary: flightSummary.querySelector("span")?.textContent.trim() || "",
    note: flightVisualization.querySelector(".flight-curve-note")?.textContent.trim() || "",
  };
}

function buildStandaloneReportHtml(data, evidenceFrames, trajectory = null, storyboard = [], angles = []) {
  const angleSection = angles.length ? `<section><h2>这一球的动作关系</h2><p>报告附关键帧，回到分析页可播放片段。</p>${angles.map(item => `<article class="angle-report"><h3>${escapeReportHtml(item.title)}</h3><div class="frames">${item.frames.map(frame => `<figure><img src="${escapeReportHtml(frame.image_data_url)}" alt="${escapeReportHtml(item.title)}，第 ${frame.frame_index + 1} 帧"><figcaption>第 ${frame.frame_index + 1} 帧</figcaption></figure>`).join("")}</div><p>${escapeReportHtml(item.observation)}</p><small>${escapeReportHtml(item.note)}</small></article>`).join("")}</section>` : "";
  const c = data.conclusion && { ...data.conclusion, title: data.playerCopy.title, observation: data.playerCopy.observation, nextShot: data.playerCopy.cue, impact: data.playerCopy.explanation, conditionalInference: data.conclusion.conditionalInference ? data.playerCopy.explanation : null, ideal: null };
  const conditionalInference = c?.conditionalInference;
  const torsoObservation = ["loading_torso_lean", "torso_change"].includes(c?.code);
  const contextOnly = ["moving_shot_context", "rear_view_context", "front_view_context", "pose_only_observation", "pose_only_body_sequence", "timing_context"].includes(c?.code);
  const frameCards = evidenceFrames.map((frame) => `<figure><img src="${frame.image_data_url}" alt="第 ${frame.frame_index + 1} 帧证据画面"><figcaption>第 ${frame.frame_index + 1} 帧 · ${Number(frame.timestamp || 0).toFixed(2)} 秒</figcaption></figure>`).join("");
  const stageCards = storyboard.map((stage) => `<article><h3>${escapeReportHtml(stage.title)}</h3><div class="frames">${stage.frames.map((frame) => `<figure><img src="${escapeReportHtml(frame.image_data_url)}" alt="${escapeReportHtml(stage.title)}，第 ${frame.frame_index + 1} 帧"><figcaption>第 ${frame.frame_index + 1} 帧</figcaption></figure>`).join("")}</div><p>${escapeReportHtml(stage.note)}</p></article>`).join("");
  const trajectorySection = trajectory ? `<section><h2>篮球路线 <small>${escapeReportHtml(trajectory.status)}</small></h2><figure class="trajectory"><img src="${escapeReportHtml(trajectory.imageDataUrl)}" alt="本次投篮的篮球路线"><figcaption>${escapeReportHtml(trajectory.note)}</figcaption></figure><article><h3>${escapeReportHtml(trajectory.count)}</h3><p>${escapeReportHtml(trajectory.summary)}</p></article></section>` : "";
  const uniqueStrengths = data.strengths.filter(item => !data.secondaryFindings.some(other => other.title === item.title));
  const strengths = uniqueStrengths.length ? `<section><h2>这球同时做得不错</h2>${uniqueStrengths.map((item) => `<article><h3>${escapeReportHtml(item.title)}</h3><p>${escapeReportHtml(item.detail)}</p></article>`).join("")}</section>` : "";
  const secondary = data.secondaryFindings.length ? `<section><h2>其他观察</h2>${data.secondaryFindings.map((item) => `<article><div class="tag">${escapeReportHtml(item.maturity.label)}</div><h3>${escapeReportHtml(item.title)}</h3><p style="white-space:pre-line">${escapeReportHtml(item.observation)}</p>${item.tip ? `<p class="report-tip"><b>小提示：</b>${escapeReportHtml(item.tip)}</p>` : ""}</article>`).join("")}</section>` : "";
  const userContext = `<section><h2>本次分析目标</h2><article><h3>${escapeReportHtml(ui.userContextSummary(data.userContext))}</h3><p>${escapeReportHtml(data.userContextGuidance)}</p></article></section>`;
  const references = data.playerCopy.references.length ? `<section><h2>${torsoObservation ? '这些资料能解释什么' : '这条判断和建议的依据'}</h2><p>${escapeReportHtml(data.playerCopy.evidenceNote || "")}</p>${data.playerCopy.references.map(source => `<article><h3><a href="${escapeReportHtml(source.url)}">${escapeReportHtml(source.title)}</a></h3><p>${escapeReportHtml(source.citation)} · ${escapeReportHtml(source.kind)} · ${escapeReportHtml(source.role)}</p><p>具体发现：${escapeReportHtml(source.finding)}</p><p>与这一球的关系：${escapeReportHtml(source.relevance)}</p><p class="report-tip">研究范围：${escapeReportHtml(source.scope)}</p><small>原文位置：${escapeReportHtml(source.locator)}</small></article>`).join("")}</section>` : "";
  const practice = data.playerCopy.practice ? `<section><h2>下一组怎么比较</h2><article><p>${escapeReportHtml(data.playerCopy.practice)}</p></article></section>` : "";
  const evidenceStatus = [
    ["动作分析", data.evidence.actionAvailable ? c?.code === "pose_only_observation" ? "只看身体姿态" : contextOnly ? "回看拍清的部分" : "可以分析" : "还没看清"],
    ["离手时刻", data.evidence.releaseConfirmed ? "已确认" : "未确认"],
    ["是否确认是本次投篮的球", data.evidence.ballIdentity === "CONFIRMED" ? "已确认" : "尚未确认"],
    ["篮球路线", data.evidence.trajectoryReady ? "可回看" : "不完整"],
    ["速度和角度", data.evidence.physicalMeasurementQualified ? "可使用" : "不显示"],
  ].map(([label, value]) => `<div><span>${label}</span><b>${value}</b></div>`).join("");
  return `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${escapeReportHtml(data.title)}</title><style>
    :root{--ink:#17201c;--muted:#65716a;--orange:#f05a28;--green:#267a55;--soft:#f1f4f1}*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#eef1ee;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}.page{width:min(980px,calc(100% - 32px));margin:32px auto;padding:48px;background:white;border-radius:24px;box-shadow:0 20px 60px #1b2a2220}header{display:flex;justify-content:space-between;gap:24px;padding-bottom:24px;border-bottom:1px solid #dde3de}.brand{color:var(--orange);font-weight:900;letter-spacing:.12em}h1{margin:8px 0 4px;font-size:36px;line-height:1.15}header p,.meta{margin:0;color:var(--muted);font-size:12px}.hero{margin:30px 0;padding:28px;color:white;background:#17201c;border-radius:18px}.tag{color:#ffb08e;font-size:11px;font-weight:800}.hero h2{margin:8px 0 14px;font-size:30px}.hero p{color:#dbe0dc}.cue{margin-top:18px;padding:16px;color:#173c2a;background:#e3f3e9;border-radius:12px}.cue b{display:block;color:var(--green)}section{margin-top:32px}section>h2{font-size:22px}section>h2 small{margin-left:8px;color:var(--green);font-size:11px}article,.rule{margin-top:12px;padding:18px;background:var(--soft);border-radius:12px}article h3{margin:2px 0 5px;font-size:17px}article p,.rule p{margin:0;color:#4e5b54}.rule{background:#fff4ed;border:1px solid #f8d8c8}.rule small{color:#8a6c5c}.frames{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.frames figure{margin:0;overflow:hidden;background:#111;border-radius:12px}.frames img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain}.frames figcaption{padding:8px 10px;color:#dce1dc;font-size:11px}.trajectory{margin:0;overflow:hidden;background:#101311;border-radius:14px}.trajectory img{display:block;width:100%;height:auto}.trajectory figcaption{padding:10px 14px;color:#dce1dc;font-size:11px}.status{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}.status div{padding:12px;background:var(--soft);border-radius:10px}.status span,.status b{display:block}.status span{color:var(--muted);font-size:10px}.footer{margin-top:34px;padding-top:18px;border-top:1px solid #dde3de;color:var(--muted);font-size:11px}.print{position:fixed;right:18px;top:18px;padding:10px 14px;color:white;background:var(--green);border:0;border-radius:9px;cursor:pointer}@media(max-width:700px){.print{position:static;display:block;width:calc(100% - 32px);margin:16px auto 0}.page{margin-top:16px;padding:24px}.frames,.status{grid-template-columns:1fr}header{display:block}}@media print{body{background:white}.page{width:100%;margin:0;padding:20px;box-shadow:none}.print{display:none}}
   .report-tip{display:block;padding:8px 12px;border-left:2px solid #dde3de;color:#53615a;font-size:14px;line-height:1.6}</style></head><body><button class="print" onclick="print()">打印 / 保存 PDF</button><main class="page"><header><div><div class="brand">P-SHOT</div><h1>单次投篮分析报告</h1><p>${escapeReportHtml(data.fileName)}</p></div><div class="meta">生成时间：${escapeReportHtml(new Date().toLocaleString("zh-CN"))}<br>分析编号：${escapeReportHtml(data.sourceFingerprint || "—")}</div></header>
  ${data.reportNotice ? `<p class="report-tip">${escapeReportHtml(data.reportNotice)}</p>` : ""}<div class="hero"><div class="tag">${escapeReportHtml(c?.maturity?.label || "本次观察")}</div><h2>${escapeReportHtml(c?.title || "关键动作还没看清")}</h2><p>${escapeReportHtml(c?.observation || "关键动作还没看清。")}</p><div class="cue"><b>${data.evidence.actionAvailable ? contextOnly ? "下一步怎么分析" : "下一球这样做" : "如果要继续分析"}</b>${escapeReportHtml(c?.nextShot || "重新拍摄一条完整投篮。")}</div></div>
  ${userContext}${angleSection}${stageCards ? `<section><h2>分段关键画面与讲解</h2><p>按动作先后回看；完整视频请在原报告页面播放。</p>${stageCards}</section>` : ""}${frameCards ? `<section><h2>主要判断的对应画面</h2><div class="frames">${frameCards}</div></section>` : ""}
  ${trajectorySection}
  <section><h2>${torsoObservation ? "要不要改" : conditionalInference ? "可能的原因" : "为什么这样建议"}</h2><article><p>${escapeReportHtml(conditionalInference || c?.impact || "—")}</p>${data.playerCopy.tip ? `<p class="report-tip"><b>小提示：</b>${escapeReportHtml(data.playerCopy.tip)}</p>` : ""}${conditionalInference ? `<small>这条解释结合了画面和教练经验，具体原因还需要试投验证。</small>` : ""}</article>${c?.ideal ? `<article><h3>更合理的动作</h3><p>${escapeReportHtml(c.ideal)}</p></article>` : ""}</section>
  ${practice}${references}${strengths}${secondary}<section><h2>这次看清了什么</h2><div class="status">${evidenceStatus}</div></section>
  <div class="footer">报告版本 ${escapeReportHtml(data.provenance.report_schema_version || "—")} · 动作测量 ${escapeReportHtml(data.provenance.action_measurement_version || "—")} · 诊断规则 ${escapeReportHtml(data.provenance.diagnostic_ruleset_version || "—")}<br>本报告只分析这一条视频中可见的动作，不替代教练现场判断或医疗评估。</div></main></body></html>`;
}

function blobAsDataUrl(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(blob);
  });
}

async function inlineReportFrame(frame) {
  if (!frame?.image_data_url || frame.image_data_url.startsWith("data:")) return frame;
  const response = await fetch(frame.image_data_url);
  if (!response.ok) throw new Error("证据画面已经过期，请重新分析后导出");
  return { ...frame, image_data_url: await blobAsDataUrl(await response.blob()) };
}

async function downloadCurrentReport() {
  if (!currentReport || !currentCoachPlan) return;
  const originalLabel = downloadReportButton.textContent;
  downloadReportButton.disabled = true;
  downloadReportButton.textContent = "正在准备报告";
  let outcomeLabel = originalLabel;
  try {
    const fileName = selectedFile?.name || "投篮视频";
    const data = ui.shareableReportData(currentReport, currentCoachPlan, fileName, currentUserContext());
    data.reportNotice = document.querySelector(".results-title h2").textContent.includes("上次") ? "上次完成的分析；新的分析尚未完成。" : "";
    const trajectory = reportTrajectory();
    const evidenceFrames = await Promise.all(reportEvidenceFrames(currentCoachPlan.primary).map(inlineReportFrame));
    const storyboard = await Promise.all(ui.shotStoryboard(currentActionForPlan, currentCoachPlan, denseObservationEvidence?.frames || []).map(async (stage) => ({
      ...stage,
      frames: await Promise.all([stage.frames[0], stage.frames[Math.floor(stage.frames.length / 2)], stage.frames.at(-1)].filter((frame, index, frames) => frames.findIndex(item => item.frame_index === frame.frame_index) === index).map(inlineReportFrame)),
    })));
    const imageFrames = (denseObservationEvidence?.frames || []).filter(frame => frame.image_data_url);
    const angles = await Promise.all(ui.shotAnalysisAngles(currentReport, currentActionForPlan, analysisBallIdentityConfirmed).map(async item => ({
      ...item,
      frames: await Promise.all(ui.angleReportFrames(imageFrames, item).map(inlineReportFrame)),
    })));
    const html = buildStandaloneReportHtml(data, evidenceFrames, trajectory, storyboard, angles);
    const url = URL.createObjectURL(new Blob([html], { type: "text/html;charset=utf-8" }));
    const link = document.createElement("a");
    const safeName = fileName.replace(/\.[^.]+$/, "").replace(/[^\w\u4e00-\u9fff-]+/g, "_");
    link.href = url;
    link.download = `P-SHOT_${safeName}_报告.html`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    outcomeLabel = "已下载";
    showNotice("报告已下载。打开后可直接查看，也可以打印或保存为 PDF。", "success");
  } catch (error) {
    outcomeLabel = "导出失败";
    console.warn("Report export failed", error);
    showNotice(error.message === "证据画面已经过期，请重新分析后导出" ? error.message : "报告没能下载。可以稍后重试，或先复制摘要保存。", "error");
  } finally {
    downloadReportButton.textContent = outcomeLabel;
    setTimeout(() => {
      downloadReportButton.disabled = false;
      downloadReportButton.textContent = originalLabel;
    }, 1800);
  }
}

function clearReport() {
  $("coachServiceNote").hidden = true;
  framesGrid.innerHTML = "";
  metricsList.innerHTML = "";
  releaseBallEvidence.innerHTML = "";
  ballTrackEvidence.innerHTML = "";
  releaseFusionEvidence.innerHTML = "";
  rawDeveloperDetails.textContent = "";
  stopObservationPlayback();
  stopProcessedReview();
  stopDiagnosisEvidence();
  stopInlineEvidence();
  diagnosisEvidenceFrames = [];
  diagnosisEvidenceCrop = null;
  diagnosisCode = null;
  denseObservationEvidence = null;
  processedReviewAction = null;
  currentReport = null;
  currentCoachPlan = null;
  currentActionForPlan = null;
  analysisAnglesSection.hidden = true;
  analysisAnglesSection.innerHTML = "";
  analysisUserContext = null;
  resultsFileName.textContent = "当前视频";
  downloadReportButton.hidden = true;
  copySummaryButton.hidden = true;
  analysisBallIdentityConfirmed = true;
  processedReview.hidden = true;
  resultsSection.hidden = true;
  secondaryFindings.hidden = true;
  secondaryFindings.innerHTML = "";
  frameInspector.hidden = true;
  renderedFrames = [];
  activeFrameIndex = 0;
  closeImageModal();
  stopProgressTimer();
  analysisProgress.hidden = true;
  setPipeline(0);
  renderWaitingState();
}

videoInput.addEventListener("change", async (event) => {
  if (videoInput.disabled) return;
  const file = event.target.files?.[0];
  if (!file) return;
  emptyPreview.querySelector("strong").textContent = "上传投篮视频";
  emptyPreview.querySelector(":scope > small").textContent = "完整拍到双脚、身体、篮球和随挥";
  chooseVideoButton.querySelector("b").textContent = "选择投篮视频";
  clearReport();
  showNotice(`已选择：${file.name}`, "success");
  dropzone.classList.add("has-file");
  dropIcon.textContent = "✓";
  selectedFile = file;
  selectedFileLabel.textContent = file.name;
  selectedFileHint.textContent = "视频已载入，可以预览并开始分析";
  browseFileLabel.textContent = "更换视频";
  resultsFileName.textContent = file.name;
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = URL.createObjectURL(file);
  videoPreview.src = videoUrl;
  videoPreview.style.display = "block";
  emptyPreview.style.display = "none";
  syncAnalyzeButton();
  resetButton.hidden = false;
  resetButton.disabled = false;
  setPipeline(1);
  try {
    await waitForMetadata(videoPreview);
    if (selectedFile !== file) return;
    renderLocalSuitability();
    const notice = localVideoNotice(file);
    showNotice(notice.message, notice.state);
  } catch (error) {
    if (selectedFile !== file) return;
    videoPreview.style.display = "none";
    emptyPreview.style.display = "grid";
    emptyPreview.querySelector("strong").textContent = file.name;
    emptyPreview.querySelector(":scope > small").textContent = "浏览器不能预览此视频编码，但仍可提交分析";
    chooseVideoButton.querySelector("b").textContent = "更换视频";
    qualityList.innerHTML = `<div class="quality-item"><div><strong>视频预览不可用</strong><small>${error.message}</small></div>${statusLabel("danger", "无法读取")}</div>`;
    showNotice("浏览器不能预览这个视频，但分析服务仍可读取；你可以继续分析或更换视频。", "neutral");
  }
});

analyzeButton.addEventListener("click", async () => {
  if (!selectedFile) {
    showNotice("请先选择一段投篮视频。", "error");
    return;
  }
  const requestedContext = ui.normalizeUserContext({ shot_distance: shotDistance.value, concern: shotConcern.value });
  const previousReport = currentReport;
  $("coachServiceNote").hidden = true;
  if (currentReport) { document.querySelector(".results-title h2").textContent = "上次完成的分析"; document.querySelector(".results-title .eyebrow").textContent = "重新分析中 · 下面保留上次结果"; }
  let succeeded = false;
  const runId = ++analysisRunId;
  analyzeButton.disabled = true;
  resetButton.disabled = true;
  videoInput.disabled = true;
  chooseVideoButton.disabled = true;
  analyzeButton.classList.add("loading");
  analyzeButton.textContent = "正在分析";
  startAnalysisProgress();
  try {
    setPipeline(2);
    const body = new FormData();
    body.append("file", selectedFile);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 960000);
    const response = await fetch("/api/analyze", { method: "POST", body, signal: controller.signal }).finally(() => clearTimeout(timeout));
    if (!response.ok) {
      const payload = await response.json().catch(() => null);
      const responseError = new Error(payload?.detail || (response.status === 501 ? "当前打开的是静态预览，分析服务没有启动" : `分析服务返回 ${response.status}`));
      responseError.status = response.status;
      throw responseError;
    }
    const report = await response.json();
    currentReport = report;
    analysisUserContext = requestedContext;
    document.querySelector(".results-title h2").textContent = "分析结果";
    document.querySelector(".results-title .eyebrow").textContent = "本次投篮";
    setPipeline(3);
    renderSuitability(report);
    renderCaptureScopeNotice(report);
    const displayFrames = ui.actionKeyframes(report);
    activeFrameIndex = Math.max(0, displayFrames.findIndex((frame) => frame.key === "release"));
    renderFrames(displayFrames);
    setPipeline(4);
    setupFrameInspector(report.dense_ball_observations);
    const eyeFailed = (report.p_eye?.execution_status || report.p_eye?.status) === "ERROR_FALLBACK_TO_LEGACY_EYE";
    const identityConfirmed = ui.ballIdentityStatus(report.p_eye, report.action_sequence) === "CONFIRMED";
    setupProcessedReview(report.dense_ball_observations, report.action_sequence, identityConfirmed);
    renderAnalysisSummary(report.release_measurement, report.ball_track_evidence, report.ball_trajectory_quality, report.action_sequence, identityConfirmed, eyeFailed);
    const coachContext = renderCoachSummary(report.action_sequence, report.release_measurement, identityConfirmed, null, eyeFailed);
    renderFlightSummary(report);
    await renderFlightVisualization(report);
    renderMetrics(report.metrics, report.action_sequence);
    renderMeasurementEvidence(report.release_measurement, report.ball_trajectory_quality, report.action_sequence);
    renderBallTrackEvidence(report.ball_track_evidence, report.release_measurement);
    renderDeveloperDetails(report);
    downloadReportButton.hidden = false;
    copySummaryButton.hidden = false;
    setPipeline(5);
    resultsSection.hidden = false;
    const poseOnlyAvailable = coachContext.plan.status === "POSE_ONLY";
    succeeded = !eyeFailed || poseOnlyAvailable;
    const actionAvailable = report.action_sequence?.status === "AVAILABLE";
    finishAnalysisProgress(!eyeFailed || poseOnlyAvailable, poseOnlyAvailable
      ? "身体动作可以回看。投篮的球或离手过程还没看清，暂不判断球路。"
      : eyeFailed ? "动作分析暂时出错。视频还在，可以重试。"
        : actionAvailable ? "分析完成，下面先显示最重要的一条建议。" : "分析结束，但没有确认到完整投篮。下面说明需要补拍什么。");
    showNotice(poseOnlyAvailable ? "这次先看身体动作，球的部分还看不清。"
      : eyeFailed ? "视觉分析未完成，已保留视频供重试。"
        : actionAvailable ? "分析完成。先看主要建议，再对照其他动作画面。" : "没有确认到完整投篮。请先看下面的原因和补拍建议。",
    poseOnlyAvailable ? "neutral" : eyeFailed ? "error" : actionAvailable ? "success" : "neutral");
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    if (coachContext.plan.available && identityConfirmed && !["POSE_ONLY", "SINGLE_OBSERVATION"].includes(coachContext.plan.status) && !["moving_shot_context", "rear_view_context", "front_view_context", "timing_context"].includes(coachContext.plan.primary?.code)) {
      $("coachServiceNote").hidden = false;
      $("coachServiceNote").textContent = "动作分析已完成，正在整理文字解读。";
      requestCoachAgentPlan(report, coachContext.actionForPlan, coachContext.plan).then((agentPlan) => {
        if (runId === analysisRunId && currentReport === report) $("coachServiceNote").hidden = true;
        if (runId === analysisRunId && currentReport === report && agentPlan !== coachContext.plan) renderCoachSummary(
          report.action_sequence, report.release_measurement, identityConfirmed, agentPlan,
        );
      }).catch((error) => {
        console.warn("Coach Agent unavailable; using deterministic analysis", error);
        if (runId === analysisRunId && currentReport === report) $("coachServiceNote").textContent = "文字解读暂时没生成，动作分析和对应画面仍可查看。";
      });
    }
  } catch (error) {
    console.warn("Analysis failed（分析失败）", error);
    const message = error.name === "AbortError" ? "分析等待超时，已停止本次等待" : "这次分析没有完成";
    const nextStep = error.name === "AbortError"
      ? "视频仍保留，可以直接重试。"
      : error.status >= 500 || error.status === 501
        ? "请确认分析服务正常后重试。"
        : error.status >= 400
          ? "请换一段可正常播放的单次投篮视频。"
          : "视频仍保留，可以直接重试。";
    finishAnalysisProgress(false, `${message}。${nextStep}`);
    showNotice(`${message}。${nextStep}`, "error");
    if (currentReport && currentReport === previousReport) document.querySelector(".results-title .eyebrow").textContent = "重试没有完成 · 下面保留上次结果";
    else {
      currentReport = currentCoachPlan = null; resultsSection.hidden = true;
      analysisSummary.className = "analysis-summary error";
      analysisSummary.innerHTML = `<div><p class="eyebrow">分析未完成</p><h2>视频还在，可以直接重试</h2><p class="section-copy">${message}。</p></div>`;
    }
  } finally {
    resetButton.disabled = false;
    videoInput.disabled = false;
    chooseVideoButton.disabled = false;
    analyzeButton.classList.remove("loading");
    analyzeButton.disabled = !serviceReady;
    analyzeButton.textContent = succeeded ? "重新分析" : "重试分析";
  }
});

resetButton.addEventListener("click", () => {
  analysisRunId += 1;
  if (videoUrl) URL.revokeObjectURL(videoUrl);
  videoUrl = null;
  selectedFile = null;
  selectedFileLabel.textContent = "选择视频";
  selectedFileHint.textContent = "MP4、MOV 等常见格式";
  browseFileLabel.textContent = "浏览文件";
  videoInput.value = "";
  videoPreview.removeAttribute("src");
  videoPreview.load();
  videoPreview.style.display = "none";
  emptyPreview.style.display = "grid";
  emptyPreview.querySelector("strong").textContent = "上传投篮视频";
  emptyPreview.querySelector(":scope > small").textContent = "完整拍到双脚、身体、篮球和随挥";
  chooseVideoButton.querySelector("b").textContent = "选择投篮视频";
  dropzone.classList.remove("has-file");
  dropIcon.textContent = "＋";
  syncAnalyzeButton();
  resetButton.hidden = true;
  resetButton.disabled = true;
  clearReport();
  showNotice("");
});

analyzeAnotherButton.addEventListener("click", () => {
  resetButton.click();
  document.querySelector(".capture-card")?.scrollIntoView({ behavior: "smooth", block: "center" });
});

document.querySelectorAll("[data-result-target]").forEach((button) => button.addEventListener("click", () => {
  const target = $(button.dataset.resultTarget);
  if (!target || target.hidden) {
    showNotice("这次没有可打开的对应内容。", "neutral");
    return;
  }
  target.open = true;
  target.scrollIntoView({ behavior: "smooth", block: "start" });
}));

for (const eventName of ["dragenter", "dragover"]) {
  captureCard.addEventListener(eventName, (event) => {
    event.preventDefault();
    captureCard.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  captureCard.addEventListener(eventName, (event) => {
    event.preventDefault();
    captureCard.classList.remove("dragging");
  });
}
captureCard.addEventListener("drop", (event) => {
  if (videoInput.disabled) return;
  const file = [...(event.dataTransfer?.files || [])].find((item) => item.type.startsWith("video/"));
  if (!file) return showNotice("请拖入一个可以播放的视频文件。", "error");
  const transfer = new DataTransfer();
  transfer.items.add(file);
  videoInput.files = transfer.files;
  videoInput.dispatchEvent(new Event("change", { bubbles: true }));
});

imageModalClose.addEventListener("click", closeImageModal);
imageModal.addEventListener("click", (event) => { if (event.target === imageModal) closeImageModal(); });
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeImageModal(); });
playObservationFrames.addEventListener("click", toggleObservationPlayback);
previousObservationFrame.addEventListener("click", () => { stopObservationPlayback(); selectObservationFrame(observationFrameIndex - 1); });
nextObservationFrame.addEventListener("click", () => { stopObservationPlayback(); selectObservationFrame(observationFrameIndex + 1); });
observationFrameSlider.addEventListener("input", () => { stopObservationPlayback(); selectObservationFrame(Number(observationFrameSlider.value)); });
document.querySelectorAll("[data-overlay]").forEach((input) => input.addEventListener("change", renderObservationFrame));
processedReviewPlay.addEventListener("click", playProcessedReview);
processedReviewPrevious.addEventListener("click", () => selectProcessedReviewFrame(processedReviewIndex - 1));
processedReviewNext.addEventListener("click", () => selectProcessedReviewFrame(processedReviewIndex + 1));
processedReviewSpeed.addEventListener("change", () => {
  const wasPlaying = Boolean(processedReviewTimer);
  stopProcessedReview();
  if (wasPlaying) playProcessedReview();
});
processedReviewSlider.addEventListener("input", () => {
  selectProcessedReviewFrame(Number(processedReviewSlider.value));
});
document.addEventListener("keydown", (event) => {
  if (processedReview.hidden || !processedReview.open || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.target.closest?.("input, select, textarea, button")) return;
  if (event.key === "ArrowLeft") selectProcessedReviewFrame(processedReviewIndex - 1);
  else if (event.key === "ArrowRight") selectProcessedReviewFrame(processedReviewIndex + 1);
  else if (event.code === "Space") playProcessedReview();
  else return;
  event.preventDefault();
});
downloadReportButton.addEventListener("click", downloadCurrentReport);
copySummaryButton.addEventListener("click", copyCurrentSummary);
serviceRetry.addEventListener("click", checkService);
chooseVideoButton.addEventListener("click", () => videoInput.click());

setPipeline(0);
renderWaitingState();
frameInspector.hidden = true;
checkService();
