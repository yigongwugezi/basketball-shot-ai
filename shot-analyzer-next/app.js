(function startPrototype() {
  "use strict";
  if (window.PShotLive) return;
  if (location.pathname.startsWith('/next/')) {
    document.body.innerHTML = '<main class="startup-error" role="alert"><h1>页面还没加载完整</h1><p>请重新加载后再上传视频。</p><button id="reload-page" class="button button-primary" type="button">重新加载</button></main>';
    delete document.documentElement.dataset.liveLoading;
    document.querySelector('#reload-page').addEventListener('click', () => location.reload());
    return;
  }

  const data = window.PShotMock;
  const model = window.PShotModel;
  if (!model.validateMock(data)) throw new Error("Invalid P·SHOT mock data");

  const views = [...document.querySelectorAll("[data-view]")];
  const routeButtons = [...document.querySelectorAll("[data-route]")];
  const liveStatus = document.querySelector("#live-status");
  const fileInput = document.querySelector("#video-file");
  const dropZone = document.querySelector("#drop-zone");
  const demoButton = document.querySelector("#demo-file");
  const startButton = document.querySelector("#start-analysis");
  const progressCard = document.querySelector("#progress-card");
  const svgNs = "http://www.w3.org/2000/svg";
  let selectedFile = null;
  let evidenceTimer = null;
  let activeFilter = "全部";
  let previewUrl = null;
  let analysisTimer = null;
  let completionTimer = null;
  const fileError = document.querySelector("#file-error");
  const videoPreview = document.querySelector("#video-preview");
  let currentResult = model.presentPlan(data.scenarios.finding.plan);
  const sourceVideo = document.querySelector("#source-video");
  const reportPanels = new Map();

  function stopEvidence() {
    window.clearInterval(evidenceTimer);
    evidenceTimer = null;
    const button = document.querySelector("#play-evidence");
    button.classList.remove("is-playing");
    button.textContent = "▶";
    button.setAttribute("aria-label", "播放证据片段");
    button.setAttribute("aria-pressed", "false");
  }

  function cancelAnalysis() {
    window.clearInterval(analysisTimer);
    window.clearTimeout(completionTimer);
    analysisTimer = completionTimer = null;
    progressCard.hidden = true;
    startButton.disabled = !selectedFile;
    startButton.textContent = "查看示例分析 →";
    document.querySelectorAll("#video-file, #demo-file, #remove-file, .context-panel input").forEach((input) => { input.disabled = false; });
    dropZone.classList.remove("is-busy");
  }

  function routeTo(route, updateHash = true) {
    const target = views.find((view) => view.dataset.view === route) || views[0];
    stopEvidence();
    videoPreview.pause();
    sourceVideo.pause();
    if (target.dataset.view !== "analyze") cancelAnalysis();
    views.forEach((view) => {
      const active = view === target;
      view.hidden = !active;
      view.classList.toggle("is-active", active);
    });
    routeButtons.forEach((button) => {
      const active = button.dataset.route === target.dataset.view;
      button.classList.toggle("is-active", active);
      active ? button.setAttribute("aria-current", "page") : button.removeAttribute("aria-current");
    });
    if (updateHash && location.hash !== `#${target.dataset.view}`) history.pushState(null, "", `#${target.dataset.view}`);
    document.title = `${target.querySelector("h1")?.textContent || "P·SHOT"} — P·SHOT`;
    window.scrollTo({ top: 0, behavior: "instant" });
    if (updateHash) {
      const title = target.querySelector("h1");
      title.tabIndex = -1;
      title.focus({ preventScroll: true });
    }
    liveStatus.textContent = `已打开${target.querySelector("h1")?.textContent || "页面"}`;
  }

  routeButtons.forEach((button) => button.addEventListener("click", (event) => {
    event.preventDefault();
    routeTo(button.dataset.route);
  }));
  function selectReportPanel(target, moveFocus = false) {
    reportPanels.forEach((panel, key) => { panel.hidden = key !== target; });
    const buttons = [...document.querySelectorAll("[data-report-target]")];
    buttons.forEach(button => {
      const active = button.dataset.reportTarget === target;
      button.setAttribute("aria-selected", String(active));
      button.tabIndex = active ? 0 : -1;
      if (active && moveFocus) button.focus();
    });
  }
  const reportTabs = [...document.querySelectorAll("[data-report-target]")];
  reportTabs.forEach((button, index) => {
    button.addEventListener("click", () => selectReportPanel(button.dataset.reportTarget));
    button.addEventListener("keydown", event => {
      let next;
      if (event.key === "ArrowRight") next = (index + 1) % reportTabs.length;
      if (event.key === "ArrowLeft") next = (index - 1 + reportTabs.length) % reportTabs.length;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = reportTabs.length - 1;
      if (next === undefined) return;
      event.preventDefault();
      selectReportPanel(reportTabs[next].dataset.reportTarget, true);
    });
  });

  function renderRecordRows(records, target, compact = false) {
    if (records.length === 0) {
      target.innerHTML = '<div class="empty-records">没有符合条件的训练记录。</div>';
      return;
    }
    target.innerHTML = records.map((record) => compact ? `
      <article class="recent-row" tabindex="0" role="button" data-open-report="${record.scenario}">
        <span class="record-icon" aria-hidden="true">↗</span>
        <div><strong>${record.title}</strong><small>${record.date} · ${record.distance} · ${record.detail}</small></div>
        <span class="record-status ${record.status === "需重拍" ? "neutral" : ""}">${record.status}</span>
        <span class="record-arrow" aria-hidden="true">→</span>
      </article>` : `
      <article class="library-row">
        <time datetime="${record.iso}">${record.date}</time>
        <span class="distance-pill">${record.distance}</span>
        <div><strong>${record.title}</strong><p>${record.detail}</p></div>
        <span class="record-status ${record.status === "需重拍" ? "neutral" : ""}">${record.status}</span>
        <button class="open-record" type="button" data-open-report="${record.scenario}" aria-label="打开 ${record.date} 的报告">→</button>
      </article>`).join("");
    target.querySelectorAll("[data-open-report]").forEach((element) => {
      const open = () => { renderScenario(element.dataset.openReport); routeTo("report"); };
      element.addEventListener("click", open);
      element.addEventListener("keydown", (event) => {
        if (element.tagName !== "BUTTON" && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); open(); }
      });
    });
  }

  renderRecordRows(data.records.slice(0, 3), document.querySelector("#home-recent-list"), true);

  const metricGrid = document.querySelector("#metric-grid");
  metricGrid.innerHTML = data.report.metrics.map((metric) => `
    <article class="metric-card ${metric.highlight ? "highlight" : ""}">
      <span>${metric.label}</span><strong>${metric.value}</strong><small>${metric.note}</small>
    </article>`).join("");

  function svgPath(points) {
    return points.map((point, index) => `${index ? "L" : "M"}${point[0]} ${point[1]}`).join(" ");
  }

  function renderExtendedReport() {
    const report = data.report;
    document.querySelector("#capture-scope").innerHTML = `<span><strong>${report.scope.title}</strong>${report.scope.text}</span>`;
    document.querySelector("#supporting-grid").innerHTML = report.supporting.map((item) => `
      <article class="supporting-card ${item.tone}">
        <span class="supporting-icon" aria-hidden="true">${item.tone === "positive" ? "✓" : "↗"}</span>
        <div><label>${item.label}</label><h3>${item.title}</h3><p>${item.detail}</p></div>
        <span>第 ${item.frame} 帧</span>
      </article>`).join("");

    const actionTimeline = document.querySelector("#action-timeline");
    actionTimeline.innerHTML = report.actionTimeline.map((item, index) => `
      <button type="button" data-action-index="${index}" class="${index === 0 ? "is-active" : ""}" aria-pressed="${index === 0}">
        <b>${item.phase}</b><small>第 ${item.frame} 帧</small>
      </button>`).join("");

    function selectAction(index) {
      const item = report.actionTimeline[index];
      document.querySelector("#action-frame-badge").textContent = `第 ${item.frame} 帧`;
      document.querySelector("#action-phase-label").textContent = item.phase;
      document.querySelector("#action-time-label").textContent = `${item.time} 秒`;
      document.querySelector("#action-note").textContent = item.note;
      const progress = index / (report.actionTimeline.length - 1);
      document.querySelector(".review-ball").style.left = `${54 + progress * 25}%`;
      document.querySelector(".review-ball").style.top = `${48 - progress * 31}%`;
      document.querySelector(".review-player").style.transform = `translateX(-50%) translateY(${-progress * 13}px) rotate(${progress * 2}deg)`;
      actionTimeline.querySelectorAll("button").forEach((button, buttonIndex) => {
        const active = buttonIndex === index;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-pressed", String(active));
      });
      document.querySelectorAll(".keyframe-card").forEach((button) => button.classList.toggle("is-active", Number(button.dataset.frame) === item.frame));
    }
    actionTimeline.querySelectorAll("button").forEach((button) => button.addEventListener("click", () => selectAction(Number(button.dataset.actionIndex))));

    const flight = report.flight;
    document.querySelector("#flight-status-chip").textContent = flight.label;
    document.querySelector("#flight-headline").textContent = flight.headline;
    document.querySelector("#flight-description").textContent = flight.description;
    document.querySelector("#flight-facts").innerHTML = `
      <span><b>${flight.observed}</b><small>直接观测帧</small></span>
      <span><b>${flight.estimated}</b><small>短暂补位帧</small></span>
      <span><b>${flight.missing}</b><small>缺失帧</small></span>`;
    document.querySelector("#observed-flight-path").setAttribute("d", svgPath(flight.points));
    document.querySelector("#estimated-flight-path").setAttribute("d", svgPath([flight.points.at(-1), ...flight.estimatedPoints]));
    const observedGroup = document.querySelector("#observed-flight-points");
    const estimatedGroup = document.querySelector("#estimated-flight-points");
    flight.points.forEach(([cx, cy]) => {
      const point = document.createElementNS(svgNs, "circle");
      point.setAttribute("class", "flight-point-observed"); point.setAttribute("cx", cx); point.setAttribute("cy", cy); point.setAttribute("r", 7);
      observedGroup.appendChild(point);
    });
    flight.estimatedPoints.forEach(([cx, cy]) => {
      const point = document.createElementNS(svgNs, "circle");
      point.setAttribute("class", "flight-point-estimated"); point.setAttribute("cx", cx); point.setAttribute("cy", cy); point.setAttribute("r", 7);
      estimatedGroup.appendChild(point);
    });

    const keyframesGrid = document.querySelector("#keyframes-grid");
    keyframesGrid.innerHTML = report.keyframes.map((item, index) => `
      <button class="keyframe-card" type="button" data-frame="${item.frame}" style="--pose-rotation:${(index - 2) * 2}deg" aria-label="查看${item.phase}，第 ${item.frame} 帧">
        <span class="keyframe-visual"></span><span><b>${item.phase} · 第 ${item.frame} 帧</b><small>${item.note}</small></span>
      </button>`).join("");
    keyframesGrid.querySelectorAll("button").forEach((button) => button.addEventListener("click", () => {
      const frame = Number(button.dataset.frame);
      const actionIndex = report.actionTimeline.reduce((best, item, index) => Math.abs(item.frame - frame) < Math.abs(report.actionTimeline[best].frame - frame) ? index : best, 0);
      selectAction(actionIndex);
      selectReportPanel("report-action", true);
      document.querySelector(".action-review-module").scrollIntoView({ behavior: "smooth", block: "center" });
    }));

    document.querySelector("#quality-list").innerHTML = report.quality.map((item) => `
      <div class="quality-row ${item.state}"><span class="quality-mark">${item.state === "pass" ? "✓" : "!"}</span><div><strong>${item.title}</strong><small>${item.detail}</small></div><span class="quality-state">${item.state === "pass" ? "可使用" : "有限使用"}</span></div>`).join("");
    document.querySelector("#pipeline-list").innerHTML = report.pipeline.map((item) => `<li class="${item.state}"><div><strong>${item.title}</strong><small>${item.detail}</small></div></li>`).join("");
    document.querySelector("#video-info-list").innerHTML = report.videoInfo.map(([term, value]) => `<div><dt>${term}</dt><dd>${value}</dd></div>`).join("");

    const technical = report.technical;
    const technicalFields = [
      ["离手状态", technical.releaseStatus], ["离手帧", technical.releaseFrame], ["投篮手", technical.shootingSide],
      ["姿态覆盖", `${technical.poseFrames} 帧`], ["篮球候选", `${technical.ballCandidateFrames} 帧`], ["证据等级", technical.evidenceGrade]
    ];
    document.querySelector("#technical-facts").innerHTML = technicalFields.map(([label, value]) => `<div><span>${label}</span><b>${value}</b></div>`).join("");
    const observationTimeline = document.querySelector("#observation-timeline");
    observationTimeline.innerHTML = technical.observationFrames.map((item, index) => `<button type="button" class="${item.state} ${index === 0 ? "is-active" : ""}" data-observation-index="${index}" aria-label="第 ${item.frame} 帧，${item.label}">f${item.frame}</button>`).join("");
    function selectObservation(index) {
      const item = technical.observationFrames[index];
      document.querySelector("#observation-readout").textContent = `第 ${item.frame} 帧 · ${item.label}`;
      observationTimeline.querySelectorAll("button").forEach((button, buttonIndex) => button.classList.toggle("is-active", buttonIndex === index));
    }
    observationTimeline.querySelectorAll("button").forEach((button) => button.addEventListener("click", () => selectObservation(Number(button.dataset.observationIndex))));
    document.querySelector("#raw-technical-data").textContent = JSON.stringify({
      release_status: technical.releaseStatus,
      release_frame: technical.releaseFrame,
      shooting_side: technical.shootingSide,
      rule_version: technical.ruleVersion,
      flight_trajectory_ready: false,
      withheld_reason: "incomplete_flight_and_missing_rim_calibration"
    }, null, 2);
    selectAction(0);
    selectObservation(0);
  }

  renderExtendedReport();
  document.querySelector(".limits-list").prepend(document.querySelector("#capture-scope"));
  document.querySelector("#report-primary").after(document.querySelector(".report-section-nav"));
  document.querySelector(".analyze-layout").after(document.querySelector(".capture-checklist"));
  const overview = document.createElement("div");
  overview.id = "report-overview";
  overview.append(document.querySelector(".supporting-section"), document.querySelector(".report-support"));
  const workspace = document.querySelector("#report-more");
  reportTabs.forEach(button => {
    const key = button.dataset.reportTarget;
    const panel = key === "report-primary" ? overview : document.getElementById(key);
    reportPanels.set(key, panel);
    button.id = `tab-${key}`;
    button.setAttribute("role", "tab");
    button.setAttribute("aria-controls", panel.id);
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", button.id);
    panel.tabIndex = 0;
    if (panel.tagName === "DETAILS") panel.open = true;
    workspace.appendChild(panel);
  });
  document.querySelector(".deep-report").remove();
  selectReportPanel("report-primary");

  function renderScenario(key) {
    const scenario = data.scenarios[key] || data.scenarios.finding;
    const result = model.presentPlan(scenario.plan, scenario.failure);
    currentResult = result;
    stopEvidence();
    const hero = document.querySelector("#report-primary");
    hero.dataset.tone = result.tone;
    document.querySelector("#report-title").textContent = "本次投篮分析";
    document.querySelector(".finding-card h2").textContent = result.title;
    document.querySelector(".finding-top .status-chip").textContent = result.label;
    document.querySelector(".finding-card > .eyebrow").textContent = "先看本次结论";
    document.querySelector(".confidence").textContent = result.isFinding ? "示例证据 · 第 18–31 帧" : "状态示例";
    document.querySelector(".finding-observation strong").textContent = result.canRetry ? "发生了什么" : "判断依据";
    document.querySelector(".finding-observation span").textContent = result.observation;
    const explanation = document.querySelector(".conditional-note p");
    explanation.replaceChildren();
    const heading = document.createElement("strong");
    heading.textContent = result.isFinding ? "可能的解释" : "如何理解";
    explanation.append(heading, document.createTextNode(result.explanation));
    document.querySelector(".cue-index").textContent = result.nextLabel;
    document.querySelector(".cue-box strong").textContent = result.cue;
    document.querySelector(".cue-box p").textContent = result.isFinding ? "建议针对刚才这一球，长期习惯需要多次投篮记录。" : "";
    document.querySelector("#result-withheld").textContent = scenario.withheld;
    document.querySelector("#result-next").textContent = result.canRetry ? "返回并重试" : result.status === "WITHHELD" ? "重新选择视频" : result.isFinding ? "按这个提示再看一球" : "继续分析下一球";
    document.querySelector("#state-evidence").hidden = result.isFinding;
    document.querySelector("#state-evidence-title").textContent = scenario.available;
    document.querySelector("#state-evidence-note").textContent = scenario.scope;
    document.querySelector(".evidence-card").hidden = !result.isFinding;
    document.querySelector("#capture-scope").hidden = !result.isFinding;
    for (const selector of [".report-section-nav", "#report-more"]) document.querySelector(selector).hidden = !result.isFinding;
    document.querySelectorAll(".finding-explanation, #state-evidence").forEach(details => { details.open = false; });
    selectReportPanel("report-primary");
    document.querySelectorAll("[data-scenario]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.scenario === key)));
    liveStatus.textContent = `示例结果：${result.label}`;
  }
  const scenarioOptions = document.querySelector("#scenario-options");
  Object.entries(data.scenarios).forEach(([key, scenario]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.scenario = key;
    button.textContent = scenario.label;
    button.addEventListener("click", () => renderScenario(key));
    scenarioOptions.appendChild(button);
  });
  document.querySelector("#result-next").addEventListener("click", () => {
    const result = currentResult;
    routeTo("analyze");
    document.querySelector("#analyze-help").textContent = result.canRetry ? "已保留所选视频，可以重新开始。当前仍为模拟流程。" : `本次提示：${result.cue}`;
  });
  renderScenario("finding");

  function selectFile(file, isDemo = false) {
    if (analysisTimer || completionTimer) return;
    if (!file && !isDemo) return;
    const allowed = ["video/mp4", "video/quicktime", "video/webm"];
    if (!isDemo && (!file || !allowed.includes(file.type))) {
      fileError.hidden = false;
      fileError.textContent = "这个文件格式暂不支持。请选择 MP4、MOV 或 WebM 视频。";
      return;
    }
    if (!isDemo && file.size > 200 * 1024 * 1024) {
      fileError.hidden = false;
      fileError.textContent = "视频超过 200 MB。请裁剪为一段单次投篮后重新选择。";
      return;
    }
    fileError.hidden = true;
    videoPreview.pause();
    videoPreview.removeAttribute("src");
    videoPreview.load();
    sourceVideo.pause();
    sourceVideo.removeAttribute("src");
    sourceVideo.load();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = isDemo ? null : URL.createObjectURL(file);
    videoPreview.hidden = isDemo;
    if (previewUrl) videoPreview.src = previewUrl;
    if (previewUrl) sourceVideo.src = previewUrl;
    document.querySelector("#source-review").hidden = !previewUrl;
    document.querySelector("#selected-video").hidden = false;
    document.querySelector("#preview-note").textContent = isDemo ? "已选择示例。报告中的骨架回放用于演示交互。" : "先确认全身与篮球在画面内，动作从准备持续到落地。";
    selectedFile = isDemo ? { name: "示例_中距离投篮.mp4", size: 8.4 * 1024 * 1024 } : file;
    dropZone.classList.add("has-file");
    document.querySelector("#file-title").textContent = selectedFile.name;
    document.querySelector("#file-hint").textContent = `${(selectedFile.size / 1024 / 1024).toFixed(1)} MB`;
    document.querySelector("#analyze-help").textContent = "演示使用固定样例报告。";
    document.querySelector(".flow-steps li:nth-child(2)").classList.add("is-active");
    startButton.disabled = false;
    liveStatus.textContent = `已选择 ${selectedFile.name}`;
  }

  fileInput.addEventListener("change", () => selectFile(fileInput.files[0]));
  videoPreview.addEventListener("error", () => {
    if (!previewUrl) return;
    document.querySelector("#preview-note").textContent = "浏览器无法预览此视频编码。可换一个 MP4 视频，或继续体验示例报告。";
  });
  document.querySelector("#remove-file").addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    videoPreview.pause();
    videoPreview.removeAttribute("src");
    videoPreview.load();
    sourceVideo.pause();
    sourceVideo.removeAttribute("src");
    sourceVideo.load();
    document.querySelector("#source-review").hidden = true;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    document.querySelector("#selected-video").hidden = true;
    fileError.hidden = true;
    dropZone.classList.remove("has-file");
    document.querySelector("#file-title").textContent = "把这一球放进来";
    document.querySelector("#file-hint").textContent = "拖入视频，或点击选择文件";
    document.querySelector("#analyze-help").textContent = "选择文件或示例视频后即可开始。";
    document.querySelector(".flow-steps li:nth-child(2)").classList.remove("is-active");
    startButton.disabled = true;
    fileInput.focus();
  });
  document.querySelector("#cancel-analysis").addEventListener("click", () => {
    cancelAnalysis();
    liveStatus.textContent = "已取消，所选视频仍保留，可以重新开始。";
    startButton.focus();
  });
  demoButton.addEventListener("click", () => selectFile(null, true));
  ["dragenter", "dragover"].forEach((type) => dropZone.addEventListener(type, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  }));
  ["dragleave", "drop"].forEach((type) => dropZone.addEventListener(type, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  }));
  dropZone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));

  const progressStages = [
    { percent: 18, title: "检查视频质量", hint: "先确认人物、篮球和完整动作是否清晰可见。" },
    { percent: 46, title: "定位关键动作", hint: "正在寻找下沉、抬球、出手和落地阶段。" },
    { percent: 74, title: "查看篮球位置", hint: "连着看身体和篮球，找到对应的动作片段。" },
    { percent: 100, title: "生成下一球提示", hint: "把最可练的一条观察整理成报告。" }
  ];

  startButton.addEventListener("click", () => {
    if (!selectedFile) return;
    startButton.disabled = true;
    startButton.textContent = "正在生成示例报告…";
    videoPreview.pause();
    document.querySelectorAll("#video-file, #demo-file, #remove-file, .context-panel input").forEach((input) => { input.disabled = true; });
    dropZone.classList.add("is-busy");
    const distance = document.querySelector('input[name="distance"]:checked').nextElementSibling.textContent;
    const goal = document.querySelector('input[name="goal"]:checked').nextElementSibling.querySelector("b").textContent;
    document.querySelector("#report-context").textContent = `${distance} · ${goal} · 示例数据，未分析所选视频`;
    progressCard.hidden = false;
    progressCard.scrollIntoView({ behavior: "smooth", block: "center" });
    let stageIndex = 0;
    const renderStage = () => {
      const stage = progressStages[stageIndex];
      document.querySelector("#progress-title").textContent = stage.title;
      document.querySelector("#progress-percent").textContent = `${stage.percent}%`;
      document.querySelector("#progress-bar").style.width = `${stage.percent}%`;
      document.querySelector("#progress-hint").textContent = stage.hint;
      document.querySelectorAll(".progress-steps li").forEach((item, index) => item.classList.toggle("is-active", index <= stageIndex));
      liveStatus.textContent = `${stage.title}，${stage.percent}%`;
      stageIndex += 1;
      if (stageIndex === progressStages.length) {
        window.clearInterval(analysisTimer);
        analysisTimer = null;
        completionTimer = window.setTimeout(() => {
          renderScenario("finding");
          routeTo("report");
        }, 650);
      }
    };
    renderStage();
    analysisTimer = window.setInterval(() => {
      renderStage();
    }, 760);
  });

  const connections = [[0,1],[1,2],[1,3],[2,4],[3,5],[1,6],[1,7],[6,7],[6,8],[7,9],[8,10],[9,11]];
  const linesGroup = document.querySelector("#skeleton-lines");
  const pointsGroup = document.querySelector("#skeleton-points");
  connections.forEach(() => linesGroup.appendChild(document.createElementNS(svgNs, "line")));
  data.snapshots[0].joints.forEach(() => pointsGroup.appendChild(document.createElementNS(svgNs, "circle")));

  function renderSnapshot(index) {
    const snapshot = model.snapshotAt(data.snapshots, index);
    [...linesGroup.children].forEach((line, lineIndex) => {
      const [from, to] = connections[lineIndex];
      line.setAttribute("x1", snapshot.joints[from][0]); line.setAttribute("y1", snapshot.joints[from][1]);
      line.setAttribute("x2", snapshot.joints[to][0]); line.setAttribute("y2", snapshot.joints[to][1]);
    });
    [...pointsGroup.children].forEach((point, pointIndex) => {
      point.setAttribute("cx", snapshot.joints[pointIndex][0]); point.setAttribute("cy", snapshot.joints[pointIndex][1]); point.setAttribute("r", pointIndex === 0 ? 8 : 6);
    });
    document.querySelector("#ball-node").setAttribute("cx", snapshot.ball[0]);
    document.querySelector("#ball-node").setAttribute("cy", snapshot.ball[1]);
    document.querySelector("#phase-label").textContent = snapshot.phase;
    document.querySelector("#frame-label").textContent = `第 ${snapshot.frame} 帧 · ${snapshot.time} 秒`;
    document.querySelector("#frame-note").textContent = snapshot.note;
  }

  const frameSlider = document.querySelector("#frame-slider");
  frameSlider.addEventListener("input", () => { stopEvidence(); renderSnapshot(frameSlider.value); });
  renderSnapshot(0);

  [["#evidence-previous", -1], ["#evidence-next", 1]].forEach(([selector, step]) => {
    document.querySelector(selector).addEventListener("click", () => {
      stopEvidence();
      frameSlider.value = Math.max(0, Math.min(data.snapshots.length - 1, Number(frameSlider.value) + step));
      renderSnapshot(frameSlider.value);
    });
  });
  document.querySelector("#evidence-speed").addEventListener("change", stopEvidence);

  const playButton = document.querySelector("#play-evidence");
  playButton.addEventListener("click", () => {
    if (evidenceTimer) {
      stopEvidence();
      liveStatus.textContent = "证据回放已暂停";
      return;
    }
    playButton.classList.add("is-playing");
    playButton.textContent = "Ⅱ";
    playButton.setAttribute("aria-label", "暂停证据片段");
    playButton.setAttribute("aria-pressed", "true");
    liveStatus.textContent = "正在播放证据片段";
    evidenceTimer = window.setInterval(() => {
      frameSlider.value = (Number(frameSlider.value) + 1) % data.snapshots.length;
      renderSnapshot(frameSlider.value);
    }, 360 / Number(document.querySelector("#evidence-speed").value));
  });

  function reportSummary() {
    return `P·SHOT 示例报告（模拟数据）\n${document.querySelector("#report-context").textContent}\n${currentResult.label}\n${currentResult.title}\n${currentResult.observation}\n${currentResult.explanation}\n下一步：${currentResult.cue}\n这次看不清的细节：${document.querySelector("#result-withheld").textContent}`;
  }
  document.querySelector("#download-summary").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([reportSummary()], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "P-SHOT-示例报告摘要.txt";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  document.querySelector("#copy-summary").addEventListener("click", async (event) => {
    const button = event.currentTarget;
    const summary = reportSummary();
    try {
      await navigator.clipboard.writeText(summary);
      button.textContent = "已复制";
      liveStatus.textContent = "报告摘要已复制";
      window.setTimeout(() => { button.textContent = "复制摘要"; }, 1500);
    } catch {
      liveStatus.textContent = "浏览器不允许自动复制，请手动选择报告内容。";
    }
  });

  const libraryList = document.querySelector("#library-list");
  const recordCount = document.querySelector("#record-count");
  const searchInput = document.querySelector("#library-search");
  function refreshLibrary() {
    const records = model.filterRecords(data.records, activeFilter, searchInput.value);
    renderRecordRows(records, libraryList);
    recordCount.textContent = `${records.length} 条`;
  }
  document.querySelectorAll("[data-filter]").forEach((button) => button.addEventListener("click", () => {
    activeFilter = button.dataset.filter;
    document.querySelectorAll("[data-filter]").forEach((item) => { item.classList.toggle("is-active", item === button); item.setAttribute("aria-pressed", String(item === button)); });
    refreshLibrary();
  }));
  searchInput.addEventListener("input", refreshLibrary);
  refreshLibrary();

  window.addEventListener("hashchange", () => routeTo(location.hash.slice(1), false));
  routeTo(location.hash.slice(1) || "home", false);
})();
