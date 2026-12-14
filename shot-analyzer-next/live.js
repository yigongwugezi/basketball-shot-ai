(function enableLiveStudio() {
  if (!location.pathname.startsWith('/next/')) return;
  window.PShotLive = true;
  window.addEventListener('DOMContentLoaded', async () => {
    const $ = selector => document.querySelector(selector);
    const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
    const load = src => new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = src; script.onload = resolve; script.onerror = reject;
      document.head.appendChild(script);
    });
    try {
      if (!window.PShotModel?.presentPlan) throw Error('Missing report presentation');
      await load('/diagnostic-catalog.js'); await load('/ui-model.js');
    }
    catch {
      document.body.innerHTML = '<main class="startup-error" role="alert"><h1>页面还没加载完整</h1><p>请重新加载后再上传视频。</p><button id="reload-page" class="button button-primary" type="button">重新加载</button></main>';
      delete document.documentElement.dataset.liveLoading;
      $('#reload-page').addEventListener('click', () => location.reload());
      return;
    }
    const ui = window.BasketballUI;
    let file = null, videoUrl = null, report = null, action = null, plan = null, context = null;
    let runId = 0, controller = null, coachController = null, identity = false;
    let evidenceFrames = [], evidenceIndex = 0, fullFrames = [], fullIndex = 0;
    let playback = null, drawToken = 0, miniStops = [], streamStop = null;
    const enableMultiShot = false; // Kept for a later session feature; current product is single-shot.
    const shotSessionHistory = [];
    const panels = new Map();
    const announce = text => { $('#summary-status').textContent = text; $('#summary-status').hidden = false; };
    const stop = () => { streamStop?.(); streamStop = null; playback = null; miniStops.forEach(stopMini => stopMini()); $('#play-evidence').textContent = '▶'; $('#play-evidence').setAttribute('aria-pressed', 'false'); $('#play-evidence').setAttribute('aria-label', '播放动作片段'); $('#evidence-toggle').textContent = '播放'; $('.video-stage').classList.remove('is-playing'); $('#full-play').textContent = '播放回放'; $('#full-play').setAttribute('aria-pressed', 'false'); };
    const cancel = () => { runId++; controller?.abort(); coachController?.abort(); controller = coachController = null; $('#progress-card').hidden = true; if (report) $('.report-header .eyebrow').textContent = '已取消等待 · 以下为上次结果'; setBusy(false); };
    function route(name) {
      if (!['home', 'analyze', 'report', 'library'].includes(name)) name = 'analyze';
      stop(); $('#video-preview').pause(); $('#source-video').pause();
      if (controller && name !== 'analyze') cancel();
      if (name === 'report' && !report) name = 'analyze';
      document.querySelectorAll('[data-view]').forEach(view => { view.hidden = view.dataset.view !== name; view.classList.toggle('is-active', !view.hidden); });
      document.querySelectorAll('[data-route]').forEach(button => { const active = button.dataset.route === name; button.classList.toggle('is-active', active); if (button.classList.contains('nav-item')) active ? button.setAttribute('aria-current', 'page') : button.removeAttribute('aria-current'); });
      if (location.hash !== `#${name}`) history.pushState(null, '', `#${name}`);
      window.scrollTo(0, 0);
    }
    function panel(name) {
      stop();
      panels.forEach((element, key) => { element.hidden = key !== name; });
      document.querySelectorAll('[data-report-target]').forEach(button => { const active = button.dataset.reportTarget === name; button.setAttribute('aria-selected', String(active)); button.tabIndex = active ? 0 : -1; });
    }
    function setBusy(busy) {
      $('#start-analysis').disabled = busy || !file;
      $('#start-analysis').textContent = busy ? '正在分析…' : '开始分析 →';
      document.querySelectorAll('#video-file, #remove-file, .context-panel input').forEach(input => { input.disabled = busy; });
      $('#drop-zone').classList.toggle('is-busy', busy);
    }
    document.querySelectorAll('[data-route]').forEach(button => button.addEventListener('click', event => { event.preventDefault(); route(button.dataset.route); }));
    $('.skip-link').addEventListener('click', event => { event.preventDefault(); $('#main-content').focus(); });
    window.addEventListener('hashchange', () => route(location.hash.slice(1) || 'analyze'));
    $('#demo-file').hidden = true;
    $('.demo-divider').hidden = true;
    $('.scenario-preview').hidden = true;
    $('.sidebar [data-route="report"] span').textContent = '本次报告';
    $('.sidebar-profile strong').textContent = '本地试用'; $('.sidebar-profile small').textContent = '视频分析工作区';
    $('.home-header .eyebrow').textContent = '投篮训练工作区';
    $('.avatar').textContent = 'P';
    $('[data-view="analyze"] > .experience-note').textContent = '上传一段投篮视频，看看动作和下一球的建议。';
    $('.report-header .eyebrow').textContent = '单次投篮 · 实际分析结果';
    $('.raw-details-next summary').textContent = '查看分析原始记录';
    $('#report-technical > summary b').textContent = '逐帧看身体和篮球';
    $('#report-technical > summary small').textContent = '点帧号查看原画';
    $('.frame-inspector-next h3').textContent = '篮球在哪些画面里能看清';
    $('.frame-inspector-next > div > p:last-child').textContent = '点帧号，查看这一帧哪些地方看清了。';
    $('.pipeline-module h3').textContent = '下一球怎么拍';
    $('.action-card p').textContent = '上传视频，查看实际动作和建议。';
    $('#home-recent-list').textContent = '完成分析后，可以在本次报告里回看。';
    $('#home-recent-list').classList.add('empty-records');
    $('#home-recent-list').previousElementSibling.querySelector('.eyebrow').textContent = '本次分析';
    $('#home-recent-list').previousElementSibling.querySelector('h2').textContent = '回看与保存';
    $('#home-recent-list').previousElementSibling.querySelector('button').textContent = '了解如何保存';
    $('#library-list').textContent = '刷新或关闭页面前，请下载这球的摘要。之后查看报告需要重新上传视频。';
    $('#library-list').classList.add('empty-records');
    $('#record-count').textContent = '0 条'; $('.library-toolbar').hidden = true; $('.library-stats').hidden = true;
    $('[data-view="library"] .page-header p:last-child').textContent = '在报告中下载摘要。';
    $('[data-view="library"] .page-header .eyebrow').textContent = '训练记录';
    $('#library-title').textContent = '先保存这一球的结果';
    $('#progress-card .progress-steps').hidden = true;
    $('#progress-card .progress-track').setAttribute('role', 'progressbar');
    $('#progress-card .progress-track').setAttribute('aria-label', '正在分析投篮，完成后自动显示结果');
    const overview = document.createElement('div'); overview.id = 'report-overview';
    overview.append($('.report-support'), $('.supporting-section'));
    const practice = document.createElement('section'); practice.id = 'report-practice'; practice.className = 'live-open-section';
    const references = document.createElement('section'); references.id = 'report-references'; references.className = 'live-open-section';
    const storyboardSection = document.createElement('section');
    storyboardSection.id = 'shot-storyboard'; storyboardSection.className = 'shot-storyboard';
    const analysisAnglesSection = document.createElement('section');
    analysisAnglesSection.id = 'shot-analysis-angles'; analysisAnglesSection.className = 'shot-analysis-angles';
    const shotSessionSection = document.createElement('section');
    shotSessionSection.className = 'shot-session-summary'; shotSessionSection.hidden = true;
    overview.prepend(analysisAnglesSection, storyboardSection);
    overview.append(shotSessionSection, practice, references);
    $('#report-primary').after($('.report-section-nav'));
    $('.analyze-layout').after($('.capture-checklist'));
    const backgroundOptions = document.createElement('details');
    backgroundOptions.className = 'optional-context';
    backgroundOptions.innerHTML = '<summary id="context-title">补充投篮背景（可选）</summary><p>不填也能分析。仅帮助教练理解你的关注点，不改变视频测量。</p>';
    const contextPanel = $('.context-panel');
    contextPanel.querySelector('.panel-heading').remove();
    contextPanel.querySelectorAll('fieldset').forEach(field => backgroundOptions.append(field));
    contextPanel.prepend(backgroundOptions);
    overview.querySelector('.drill-plan').closest('details').hidden = true;
    function openSection(details, title) {
      const section = document.createElement('section'); section.className = `${details.className} live-open-section`;
      const heading = document.createElement('h3'); heading.textContent = title; section.append(heading);
      [...details.children].filter(child => child.tagName !== 'SUMMARY').forEach(child => section.append(child));
      details.replaceWith(section);
    }
    openSection($('.finding-explanation'), '为什么这样建议');
    openSection(overview.querySelector('.metric-disclosure'), '画面里为什么能看出这一点');
    openSection(overview.querySelector('.limits-list').closest('details'), '这次看清了什么，还有哪些看不清');
    const tabs = [...document.querySelectorAll('[data-report-target]')];
    tabs.forEach((button, index) => {
      const name = button.dataset.reportTarget;
      const element = name === 'report-primary' ? overview : document.getElementById(name);
      panels.set(name, element); $('#report-more').append(element);
      button.id = `tab-${name}`; button.setAttribute('role', 'tab'); button.setAttribute('aria-controls', element.id);
      element.setAttribute('role', 'tabpanel'); element.setAttribute('aria-labelledby', button.id);
      if (element.tagName === 'DETAILS') element.open = true;
      button.addEventListener('click', () => panel(name));
      button.addEventListener('keydown', event => {
        const offset = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
        const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : offset ? (index + offset + tabs.length) % tabs.length : null;
        if (next !== null) { event.preventDefault(); panel(tabs[next].dataset.reportTarget); tabs[next].focus(); }
      });
    });
    $('.deep-report').remove();
    $('#report-primary').before($('#source-review'));
    $('#source-review').open = true;
    $('#source-review summary b').textContent = '完整投篮视频';
    $('#source-review summary small').textContent = '先看完整动作，再看下面分段讲解';
    $('#evidence-svg').replaceWith(Object.assign(document.createElement('canvas'), { id: 'live-evidence' }));
    $('.video-stage').setAttribute('aria-label', '原视频上的动作片段');
    $('#evidence-previous').after(Object.assign(document.createElement('button'), { id: 'evidence-toggle', type: 'button', textContent: '播放' }));
    $('.stage-top span:last-child').textContent = '实际画面';
    $('.stage-legend span:first-child').lastChild.textContent = '身体动作';
    $('.review-visual').innerHTML = '<canvas id="live-full"></canvas>';
    $('.review-visual').removeAttribute('aria-hidden');
    $('#action-timeline').after(Object.assign(document.createElement('div'), { className: 'evidence-controls', innerHTML: '<button id="full-previous" type="button">−1 帧</button><button id="full-play" type="button">播放回放</button><button id="full-next" type="button">+1 帧</button><label>回放速度 <select id="full-speed" aria-label="完整动作回放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select></label><input id="full-slider" type="range" min="0" max="0" value="0" aria-label="完整动作回放进度">' }));
    $('.flight-court').remove();
    $('.next-step-banner').hidden = true;
    const style = document.createElement('style');
    style.textContent = '#live-evidence{width:100%;height:auto;display:block}#live-full{width:100%;height:100%;object-fit:contain;background:#15211d}.keyframe-visual:has(img){background:none}.keyframe-visual img{width:100%;height:100%;object-fit:contain}.keyframe-visual:has(img)::before,.keyframe-visual:has(img)::after{display:none}.supporting-section>details{margin-top:16px}.supporting-section>details>summary{cursor:pointer;color:var(--muted)}#full-slider{min-width:0;flex:1}.technical-facts b{overflow-wrap:anywhere}';
    document.head.append(style);

    function selectFile(next) {
      if (controller) return;
      if (next && (!/^video\//.test(next.type) && !/\.(mp4|mov|webm)$/i.test(next.name) || next.size > 200 * 1024 * 1024)) {
        $('#file-error').hidden = false; $('#file-error').textContent = '请选择不超过 200 MB 的 MP4、MOV 或 WebM 视频。'; return;
      }
      cancel(); stop(); file = next; report = action = plan = null;
      $('#summary-status').hidden = true;
      $('#coach-service-note').hidden = true;
      if (videoUrl) URL.revokeObjectURL(videoUrl);
      videoUrl = next ? URL.createObjectURL(next) : null;
      for (const video of [$('#video-preview'), $('#source-video')]) { video.pause(); video.removeAttribute('src'); if (videoUrl) video.src = videoUrl; video.load(); }
      $('#selected-video').hidden = !next; $('#video-preview').hidden = !next; $('#source-review').hidden = !next;
      $('#file-error').hidden = true; $('#drop-zone').classList.toggle('has-file', Boolean(next));
      $('#preview-note').textContent = '先确认全身与篮球在画面内，动作从准备持续到落地。';
      $('#source-review summary small').textContent = '先看完整动作，再看下面分段讲解';
      $('#file-title').textContent = next?.name || '把这一球放进来'; $('#file-hint').textContent = next ? `${(next.size / 1048576).toFixed(1)} MB · 已选择` : '拖入视频，或点击选择文件';
      $('#analyze-help').textContent = next ? '已就绪。首次分析可能需要几分钟，完成后会自动显示结果。' : '选择视频后即可开始。'; setBusy(false);
    }
    $('#video-file').addEventListener('change', () => selectFile($('#video-file').files[0]));
    $('#remove-file').addEventListener('click', () => { selectFile(null); $('#video-file').value = ''; });
    ['dragenter', 'dragover'].forEach(type => $('#drop-zone').addEventListener(type, event => { event.preventDefault(); $('#drop-zone').classList.add('is-dragging'); }));
    ['dragleave', 'drop'].forEach(type => $('#drop-zone').addEventListener(type, event => { event.preventDefault(); $('#drop-zone').classList.remove('is-dragging'); }));
    $('#drop-zone').addEventListener('drop', event => { if (event.dataTransfer?.files.length) selectFile(event.dataTransfer.files[0]); });
    $('#cancel-analysis').textContent = '取消等待'; $('#cancel-analysis').addEventListener('click', () => { cancel(); $('#analyze-help').textContent = '已停止等待，视频仍保留。后台可能还在完成分析。'; });
    $('#video-preview').addEventListener('error', () => { if (videoUrl) $('#preview-note').textContent = '这个视频无法预览，可以开始分析。'; });
    $('#source-video').addEventListener('error', () => { if (videoUrl) $('#source-review summary small').textContent = '浏览器播不了这个编码，可以查看下方的逐帧动作回放。'; });
    $('#source-review').addEventListener('toggle', () => { if (!$('#source-review').open) $('#source-video').pause(); });
    $('#result-next').addEventListener('click', () => route('analyze'));

    function showFrameNotice(canvas, frame, loading = false) {
      delete canvas.dataset.frame; delete canvas.dataset.loading; delete canvas.dataset.loadError;
      canvas.dataset[loading ? 'loading' : 'loadError'] = 'true';
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', loading ? `正在加载第 ${frame.frame_index + 1} 帧` : `第 ${frame.frame_index + 1} 帧没有加载出来，可以先回看原视频`);
      const ctx = canvas.getContext('2d'); ctx.save(); ctx.fillStyle = '#15211d'; ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.font = `${Math.max(14, Math.min(22, canvas.width / 28))}px sans-serif`;
      ctx.fillText(loading ? '正在加载这一帧' : '这一帧没有加载出来', canvas.width / 2, canvas.height / 2 - 10, canvas.width - 24);
      ctx.fillText(loading ? '稍后显示动作画面' : '可以先回看原视频', canvas.width / 2, canvas.height / 2 + 20, canvas.width - 24); ctx.restore();
    }
    function draw(frame, canvas, focus = false, finding = null, windowFrames = evidenceFrames, source = null) {
      if (!frame?.image_data_url) return;
      const token = ++drawToken; canvas.dataset.drawToken = token; const image = source || new Image();
      if (!source && !canvas.dataset.frame) showFrameNotice(canvas, frame, true);
      const paint = () => {
        if (String(token) !== canvas.dataset.drawToken) return;
        delete canvas.dataset.loadError;
        delete canvas.dataset.loading;
        canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', source?.dataset.observationMissing === 'true' ? '原视频画面，此刻未叠加动作标记' : `第 ${frame.frame_index + 1} 帧动作画面。${ui.poseFrameNote(frame)}`);
        const spec = ui.evidenceSpec(focus ? finding?.focusCode || finding?.code || plan?.primary?.focusCode || plan?.primary?.code : 'chain_timing', action?.shooting_side);
        const crop = focus ? ui.evidenceCrop(windowFrames, spec) : null;
        const x = Math.max(0, crop?.x || 0), y = Math.max(0, crop?.y || 0);
        const imageWidth = source ? report.metadata.width : image.width;
        const imageHeight = source ? report.metadata.height : image.height;
        const width = Math.max(1, Math.min(crop?.width || imageWidth, imageWidth - x));
        const height = Math.max(1, Math.min(crop?.height || imageHeight, imageHeight - y));
        canvas.width = Math.round(width); canvas.height = Math.round(height);
        const sx = source ? image.videoWidth / imageWidth : 1, sy = source ? image.videoHeight / imageHeight : 1;
        const ctx = canvas.getContext('2d'); ctx.drawImage(image, x * sx, y * sy, width * sx, height * sy, 0, 0, width, height);
        const points = source?.dataset.observationMissing === 'true' ? [] : frame.pose?.keypoints || [];
        const segments = spec.segments; ctx.strokeStyle = '#4ce2a5'; ctx.lineWidth = Math.max(1.5, width / 300);
        ctx.setLineDash(frame.pose?.pose_observation_type === 'ESTIMATED_SHORT_GAP' ? [5, 4] : []);
        segments.forEach(([a, b]) => { if (points[a]?.confidence >= .25 && points[b]?.confidence >= .25) { ctx.beginPath(); ctx.moveTo(points[a].x - x, points[a].y - y); ctx.lineTo(points[b].x - x, points[b].y - y); ctx.stroke(); } });
        ctx.setLineDash([]);
        const box = source?.dataset.observationMissing !== 'true' && identity && frame.selected_ball_observation ? frame.bbox : null;
        if ((!focus || spec.ball) && box?.length === 4) { ctx.strokeStyle = '#fdd34e'; ctx.strokeRect(box[0] - x, box[1] - y, box[2] - box[0], box[3] - box[1]); }
        canvas.dataset.frame = frame.frame_index;
        canvas.dataset.frameSource = frame.image_data_url;
      };
      if (source) { paint(); return; }
      image.onload = paint;
      image.onerror = () => {
        if (String(token) !== canvas.dataset.drawToken) return;
        showFrameNotice(canvas, frame);
      };
      image.src = frame.image_data_url;
    }
    function showEvidence(index, source = null) {
      evidenceIndex = Math.max(0, Math.min(evidenceFrames.length - 1, index)); const frame = evidenceFrames[evidenceIndex]; if (!frame) return;
      $('#frame-slider').value = evidenceIndex;
      $('#frame-label').textContent = `第 ${frame.frame_index + 1} 帧 · ${Number(frame.timestamp).toFixed(2)} 秒`;
      $('#frame-note').textContent = frame.pose?.pose_observation_type === 'ESTIMATED_SHORT_GAP' ? ui.poseFrameNote(frame) : '回看这段动作，对照上面的观察'; $('#phase-label').textContent = '对应动作'; draw(frame, $('#live-evidence'), true, null, evidenceFrames, source);
      if (source?.dataset.observationMissing === 'true') $('#frame-label').textContent = `原视频 ${Number(source.dataset.mediaTime).toFixed(2)} 秒 · 此刻未标注动作点`;
    }
    function showFull(index, source = null) {
      fullIndex = Math.max(0, Math.min(fullFrames.length - 1, index)); const frame = fullFrames[fullIndex]; if (!frame) return;
      $('#full-slider').value = fullIndex; $('#action-time-label').textContent = `${Number(frame.timestamp).toFixed(2)} 秒 · 第 ${frame.frame_index + 1} 帧`;
      $('#action-note').textContent = `${ui.poseFrameNote(frame)}${identity && frame.selected_ball_observation ? '黄框标出篮球。' : '这一帧没有确认投篮的球位。'}`;
      const phase = action?.status === 'AVAILABLE' && action.pose_identity_continuity?.status !== 'UNSTABLE'
        ? action.phases?.find(phase => frame.frame_index >= phase.start_frame && frame.frame_index <= phase.end_frame) : null;
      $('#action-phase-label').textContent = phase && (identity || !['release', 'follow_through'].includes(phase.key)) ? ui.actionPhaseLabel(phase) : '动作回看';
      draw(frame, $('#live-full'), false, null, fullFrames, source);
      if (source?.dataset.observationMissing === 'true') { $('#action-time-label').textContent = `原视频 ${Number(source.dataset.mediaTime).toFixed(2)} 秒`; $('#action-note').textContent = '此刻未叠加动作标记，请看原画面。'; }
    }
    // Decode the uploaded video once per playing clip; JPEGs remain for exact-frame inspection.
    function streamClip(frames, index, speed, show, done) {
      const video = document.createElement('video');
      video.muted = true; video.playsInline = true; video.preload = 'auto'; video.hidden = true;
      document.body.append(video);
      let cancelled = false, callback = null;
      const clean = () => { cancelled = true; video.pause(); if (callback !== null) {
        if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(callback); else cancelAnimationFrame(callback);
      } video.removeAttribute('src'); video.load(); video.remove(); };
      streamStop = clean;
      const fail = () => { if (!cancelled) { done(); announce('浏览器暂时播不了这段视频，可以使用上一帧、下一帧继续查看。'); } };
      const schedule = () => { callback = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(now => tick(now, { mediaTime: video.currentTime })); };
      const tick = (now, metadata) => {
        if (cancelled) return;
        const time = metadata.mediaTime;
        if (time > frames.at(-1).timestamp + .001) { done(); return; }
        while (index < frames.length - 1 && frames[index + 1].timestamp <= time + .001) index++;
        // Never put a previous observation on a different video frame across a tracking gap.
        video.dataset.observationMissing = String(Math.abs(time - frames[index].timestamp) > .002);
        video.dataset.mediaTime = time;
        show(index, video);
        schedule();
      };
      video.addEventListener('error', fail);
      video.addEventListener('ended', () => { if (!cancelled) done(); });
      video.addEventListener('loadedmetadata', () => {
        if (cancelled) return;
        video.playbackRate = speed;
        video.currentTime = frames[index].timestamp;
        schedule(); video.play().catch(fail);
      }, { once: true });
      video.src = videoUrl;
    }
    function play(full = false) {
      const button = full ? $('#full-play') : $('#play-evidence');
      if (playback && button.getAttribute('aria-pressed') === 'true') return stop();
      stop(); const frames = full ? fullFrames : evidenceFrames; if (!frames.length) return;
      let index = full ? fullIndex : evidenceIndex; if (index >= frames.length - 1) index = 0;
      button.textContent = full ? '暂停回放' : 'Ⅱ'; button.setAttribute('aria-pressed', 'true');
      if (!full) { button.setAttribute('aria-label', '暂停证据片段'); $('.video-stage').classList.add('is-playing'); $('#evidence-toggle').textContent = '暂停'; }
      playback = true;
      streamClip(frames, index, Number($(full ? '#full-speed' : '#evidence-speed').value), full ? showFull : showEvidence, stop);
    }
    $('#frame-slider').addEventListener('input', () => { stop(); showEvidence(Number($('#frame-slider').value)); });
    $('#full-slider').addEventListener('input', () => { stop(); showFull(Number($('#full-slider').value)); });
    $('#play-evidence').addEventListener('click', () => play()); $('#full-play').addEventListener('click', () => play(true));
    $('#evidence-toggle').addEventListener('click', () => play());
    $('#live-evidence').addEventListener('click', () => play());
    for (const [selector, step, full] of [['#evidence-previous', -1, false], ['#evidence-next', 1, false], ['#full-previous', -1, true], ['#full-next', 1, true]]) $(selector).addEventListener('click', () => { stop(); (full ? showFull : showEvidence)((full ? fullIndex : evidenceIndex) + step); });
    $('#evidence-speed').addEventListener('change', stop); $('#full-speed').addEventListener('change', stop);

    function mountMiniEvidence(host, finding) {
      const center = finding.frameIndex;
      const start = Number.isFinite(finding.startFrame) ? finding.startFrame : center - 12;
      const end = Number.isFinite(finding.endFrame) ? finding.endFrame : center + 12;
      const frames = fullFrames.filter(frame => frame.frame_index >= start && frame.frame_index <= end);
      if (!frames.length) { host.textContent = '本项暂无动作片段。'; return; }
      host.innerHTML = `<canvas aria-label="${escape(finding.title)}的动作片段"></canvas><p class="mini-frame-label"></p><div class="mini-controls"><button type="button" data-mini="previous" aria-label="上一帧">−1 帧</button><button type="button" data-mini="play" aria-label="播放或暂停${escape(finding.title)}片段" aria-pressed="false">播放片段</button><button type="button" data-mini="next" aria-label="下一帧">+1 帧</button><label>速度<select aria-label="回放速度"><option value="0.25">0.25×</option><option value="0.5" selected>0.5×</option><option value="1">1×</option></select></label></div>`;
      const canvas = host.querySelector('canvas'), playButton = host.querySelector('[data-mini="play"]');
      let index = 0, timer = null;
      const show = (nextIndex = index, source = null) => {
        index = nextIndex;
        const frame = frames[index];
        host.querySelector('.mini-frame-label').textContent = `第 ${frame.frame_index + 1} 帧 · ${Number(frame.timestamp).toFixed(2)} 秒${frame.pose?.pose_observation_type === 'ESTIMATED_SHORT_GAP' ? ` · ${ui.poseFrameNote(frame)}` : ''}`;
        draw(frame, canvas, true, finding, frames, source);
        if (source?.dataset.observationMissing === 'true') host.querySelector('.mini-frame-label').textContent = `原视频 ${Number(source.dataset.mediaTime).toFixed(2)} 秒 · 此刻未标注动作点`;
      };
      const stopMini = () => { timer = null; playButton.textContent = '播放片段'; playButton.setAttribute('aria-pressed', 'false'); };
      miniStops.push(stopMini);
      host.querySelector('[data-mini="previous"]').addEventListener('click', () => { stop(); index = Math.max(0, index - 1); show(); });
      host.querySelector('[data-mini="next"]').addEventListener('click', () => { stop(); index = Math.min(frames.length - 1, index + 1); show(); });
      host.querySelector('select').addEventListener('change', stop);
      playButton.addEventListener('click', () => {
        if (timer) return stop(); stop();
        if (index >= frames.length - 1) index = 0;
        playButton.textContent = '暂停'; playButton.setAttribute('aria-pressed', 'true');
        timer = true;
        streamClip(frames, index, Number(host.querySelector('select').value), show, stop);
      });
      show();
    }

    function renderStoryboard() {
      const stages = ui.shotStoryboard(action, plan, fullFrames);
      storyboardSection.hidden = !stages.length;
      if (!stages.length) { storyboardSection.innerHTML = ''; return; }
      const release = identity && action.release_event_status !== 'UNVERIFIED_FALLBACK' ? action.release_frame : null;
      const timingTrusted = action.timing_quality?.supports_physical_timing !== false;
      const moment = frame => {
        if (!Number.isFinite(release) || !timingTrusted) return `第 ${frame + 1} 帧`;
        if (frame === release) return '离手附近';
        const seconds = Math.abs((frame - release) / (report.metadata?.fps || 30)).toFixed(2);
        return `离手${frame < release ? '前' : '后'} ${seconds} 秒`;
      };
      storyboardSection.innerHTML = `<div class="storyboard-heading"><div><h2>把这一球分段看</h2></div><span>${stages.length} 段</span></div>
        <nav class="storyboard-timeline" aria-label="动作片段">${stages.map((stage, index) => `<button type="button" data-story-jump="${index}"><b>${escape(stage.title)}</b><small>${moment(stage.startFrame)} 至 ${moment(stage.endFrame)}</small></button>`).join('')}</nav>
        <div class="storyboard-list">${stages.map((stage, index) => `<article class="storyboard-card${stage.focus ? ' story-focus' : ''}" id="story-stage-${index}">
          <div class="storyboard-clip mini-evidence" data-story-clip="${index}"></div>
          <div class="storyboard-copy"><span>片段 ${index + 1} · 第 ${stage.startFrame + 1}～${stage.endFrame + 1} 帧</span><h3>${escape(stage.title)}</h3>
          <p>${escape(stage.note)}</p>
          <button type="button" class="story-full-link" data-story-full="${stage.startFrame}">在完整动作中回看</button></div></article>`).join('')}</div>
        <details class="storyboard-chart"><summary>对照膝、肘角度变化</summary><div id="story-chart"></div><p>曲线显示画面里膝和肘的角度变化。空白处缺少测量值。</p></details>`;
      storyboardSection.querySelectorAll('[data-story-clip]').forEach(host => {
        const stage = stages[Number(host.dataset.storyClip)];
        mountMiniEvidence(host, { title: stage.title, code: stage.focus ? plan.primary?.code : 'maintain',
          startFrame: stage.startFrame, endFrame: stage.endFrame, frameIndex: stage.startFrame });
      });
      storyboardSection.querySelectorAll('[data-story-jump]').forEach(button => button.addEventListener('click', () => {
        const card = storyboardSection.querySelector(`#story-stage-${button.dataset.storyJump}`);
        card.scrollIntoView({ behavior: 'smooth', block: 'center' });
        card.querySelector('[data-mini="play"]')?.click();
      }));
      storyboardSection.querySelectorAll('[data-story-full]').forEach(button => button.addEventListener('click', () => {
        panel('report-action'); showFull(Math.max(0, fullFrames.findIndex(frame => frame.frame_index >= Number(button.dataset.storyFull))));
        $('#report-action').scrollIntoView({ behavior: 'smooth', block: 'start' });
      }));
      const rows = (action.series || []).filter(row => Number.isFinite(row.frame_index));
      const chart = storyboardSection.querySelector('#story-chart');
      if (!rows.length) { chart.textContent = '这次没有连续的关节角度，先看上面的动作片段。'; return; }
      const first = Math.min(...rows.map(row => row.frame_index)), last = Math.max(...rows.map(row => row.frame_index));
      const path = key => { let drawing = false, previous = null; return rows.map(row => {
        const value = row[key];
        if (!Number.isFinite(value) || row.pose_identity_break || row.pose_identity_ambiguous) { drawing = false; previous = null; return ''; }
        const x = 24 + 672 * (row.frame_index - first) / Math.max(1, last - first);
        const y = 158 - 132 * Math.max(0, Math.min(180, value)) / 180;
        const command = !drawing || row.frame_index - previous > 2 ? 'M' : 'L';
        drawing = true; previous = row.frame_index; return `${command}${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' '); };
      chart.innerHTML = `<svg viewBox="0 0 720 190" role="img" aria-label="膝和投篮侧肘角度随动作变化的曲线"><path d="${path('knee_angle_deg')}" class="story-knee"/><path d="${path('elbow_angle_deg')}" class="story-elbow"/>${Number.isFinite(release) && release >= first && release <= last ? `<line x1="${24 + 672 * (release - first) / Math.max(1, last - first)}" x2="${24 + 672 * (release - first) / Math.max(1, last - first)}" y1="20" y2="160" class="story-release"/>` : ''}</svg><div class="story-chart-legend"><span>膝角</span><span>投篮侧肘角</span>${Number.isFinite(release) ? '<span>离手附近</span>' : ''}</div>`;
    }

    function renderAnalysisAngles() {
      const items = ui.shotAnalysisAngles(report, action, identity);
      analysisAnglesSection.hidden = !items.length;
      if (!items.length) { analysisAnglesSection.innerHTML = ''; return; }
      analysisAnglesSection.innerHTML = `<div class="storyboard-heading"><div><h2>这一球的动作关系</h2></div></div>
        <div class="shot-angle-grid">${items.map((item, index) => `<article class="shot-angle-card"><div class="shot-angle-clip mini-evidence" data-angle-clip="${index}"></div><div class="shot-angle-copy"><h3>${escape(item.title)}</h3><p>${escape(item.observation)}</p><small>${escape(item.note)}</small>${Number.isFinite(item.frameIndex) ? `<button type="button" data-angle-frame="${item.frameIndex}">在完整动作中回看第 ${item.frameIndex + 1} 帧</button>` : ''}</div></article>`).join('')}</div>`;
      analysisAnglesSection.querySelectorAll('[data-angle-clip]').forEach(host => {
        const item = items[Number(host.dataset.angleClip)];
        mountMiniEvidence(host, { ...item, frameIndex: item.startFrame });
      });
      analysisAnglesSection.querySelectorAll('[data-angle-frame]').forEach(button => button.addEventListener('click', () => {
        panel('report-action');
        const index = fullFrames.findIndex(frame => frame.frame_index === Number(button.dataset.angleFrame));
        if (index < 0) return;
        showFull(index);
        $('#report-action').scrollIntoView({ behavior: 'smooth', block: 'start' });
      }));
    }

    function renderShotSession() {
      const view = action.pose_view_context?.status;
      const qualified = plan.available && action.pose_identity_continuity?.status !== 'UNSTABLE' && plan.primary?.code && !['moving_shot_context', 'rear_view_context', 'front_view_context', 'timing_context', 'pose_only_observation', 'pose_only_body_sequence'].includes(plan.primary.code);
      shotSessionHistory.push({
        fingerprint: report.analysis_provenance?.source_fingerprint,
        name: file?.name || '投篮视频', title: ui.playerReport(plan).title,
        code: qualified ? plan.primary.code : null,
        setup: qualified && context?.shot_distance && action.shooting_side && view ? `${context.shot_distance}|${action.shooting_side}|${view}` : null,
      });
      const session = ui.shotSessionSummary(shotSessionHistory);
      shotSessionSection.hidden = !session;
      if (!session) return;
      shotSessionSection.innerHTML = `<h2>这一组投篮</h2><p>本页已分析 ${session.records.length} 条不同视频。按距离、投篮侧和机位相同的可比视频统计。</p>
        ${session.repeated.length ? `<p><b>重复出现：</b>${session.repeated.map(item => `${escape(item.title)}（${item.count}/${session.comparableCount} 球）`).join('；')}</p>` : `<p>${session.comparableCount < 2 ? '同条件下还不足两球，先保留逐球记录。' : '同条件下暂未出现重复的主要观察。'}</p>`}
        <ol>${session.records.map(item => `<li><span>${escape(item.name)}</span><b>${escape(item.title)}</b></li>`).join('')}</ol><small>刷新前请保存本页结果。</small>`;
    }

    function renderPrimary() {
      stop(); miniStops = []; const copy = ui.playerReport(plan), state = window.PShotModel.presentPlan(plan);
      $('.finding-card h2').textContent = copy.title; $('.finding-top .status-chip').textContent = state.label;
      $('.finding-card > .eyebrow').textContent = '这球先看这一点'; $('.finding-observation strong').textContent = '我看到了什么'; $('.finding-observation span').textContent = copy.observation;
      $('.cue-index').textContent = state.nextLabel; $('.cue-box strong').textContent = copy.cue; $('.cue-box p').textContent = '';
      const torsoObservation = ['loading_torso_lean', 'torso_change'].includes(plan.primary?.code);
      $('.finding-explanation > h3').textContent = torsoObservation ? '要不要改' : '为什么这样建议';
      $('.conditional-note p').innerHTML = `${escape(copy.explanation)}${copy.tip ? `<small class="report-tip"><b>小提示</b><br>${escape(copy.tip)}</small>` : ''}`;
      $('#result-withheld').textContent = ui.coachPresentation(plan).scope;
      $('#result-next').textContent = state.canRetry ? '返回并重试' : plan.available ? '再看下一球' : '返回选择视频'; $('#state-evidence').hidden = true;
      const primary = plan.primary || {}; const center = primary.frameIndex ?? action.release_frame;
      evidenceFrames = fullFrames.filter(frame => Number.isFinite(primary.startFrame) && Number.isFinite(primary.endFrame) ? frame.frame_index >= primary.startFrame && frame.frame_index <= primary.endFrame : Math.abs(frame.frame_index - center) <= 12);
      $('.evidence-card').hidden = !evidenceFrames.length; $('.confidence').textContent = evidenceFrames.length ? `对应第 ${evidenceFrames[0].frame_index + 1}～${evidenceFrames.at(-1).frame_index + 1} 帧` : '本项暂无回放';
      $('.stage-legend span:last-child').hidden = !identity;
      $('#frame-slider').max = Math.max(0, evidenceFrames.length - 1); showEvidence(0);
      const releaseRange = ui.releaseFrameRange(action, identity);
      $('#metric-grid').innerHTML = `<article class="metric-card evidence-text"><span>对应画面里的动作</span>${copy.evidenceParts.map(part => `<p>${escape(part)}</p>`).join('')}</article><article class="metric-card release-reference"><span>球离手的时刻</span><strong>${escape(releaseRange)}</strong><small>${releaseRange === '未确认' ? '还没看清球从手边离开的连续过程，暂不标出离手帧。' : '球大约在这几帧之间离开手；标出的区间包含判读误差。'}</small></article>`;
      const supporting = copy.supporting;
      $('#supporting-title').textContent = '其他动作与对应画面';
      const groups = [
        ['finding', '其他值得留意的动作'], ['observed', '这一球的其他表现'], ['withheld', '这次还没看清的地方'],
      ];
      $('#supporting-grid').innerHTML = groups.map(([status, title]) => {
        const items = supporting.map((item, index) => ({ item, index })).filter(({ item }) => (item.state || 'finding') === status);
        if (!items.length) return '';
        return `<section class="supporting-group"><h3 class="supporting-group-title">${title}</h3>${items.map(({ item, index }) => {
          const simple = ui.playerReport({ status: 'PILOT_FINDING', headline: item.title, primary: item, drill: item.cue, impact: item.impact });
          return `<article class="supporting-card live-supporting-card"><div class="supporting-copy"><h4>${escape(simple.title)}</h4><p>${escape(status === 'finding' ? simple.observation : item.detail)}</p>${status === 'finding' && item.detail !== simple.observation ? `<p class="supporting-measurement">${escape(item.detail)}</p>` : ''}${(item.tip || simple.tip) ? `<aside class="report-tip"><b>小提示</b><br>${escape(item.tip || simple.tip)}</aside>` : ''}${Number.isFinite(item.frameIndex) ? `<button type="button" class="text-button" data-find-frame="${item.frameIndex}">在完整动作里回看</button>` : ''}</div>${status !== 'withheld' && Number.isFinite(item.frameIndex) ? `<div class="mini-evidence" data-evidence-index="${index}"></div>` : ''}</article>`;
        }).join('')}</section>`;
      }).join('') || '<p>没有其他需要优先处理的观察。</p>';
      $('#supporting-grid').querySelectorAll('[data-evidence-index]').forEach(host => mountMiniEvidence(host, supporting[Number(host.dataset.evidenceIndex)]));
      renderStoryboard();
      renderAnalysisAngles();
      if (enableMultiShot) renderShotSession();
      $('#supporting-grid').querySelectorAll('[data-find-frame]').forEach(button => button.addEventListener('click', () => { panel('report-action'); showFull(fullFrames.findIndex(frame => frame.frame_index >= Number(button.dataset.findFrame))); }));
      $('#report-primary').dataset.tone = state.tone;
      $('.confidence').removeAttribute('title');
      $('#report-practice').hidden = !copy.practice;
      $('#report-practice').innerHTML = copy.practice ? `<h3>下一组怎么比较</h3><p>${escape(copy.practice)}</p>` : '';
      $('#report-references').hidden = !copy.references.length;
      $('#report-references').innerHTML = copy.references.length ? `<h3>${torsoObservation ? '这些资料能解释什么' : '这条判断和建议的依据'}</h3>${copy.evidenceNote ? `<p>${escape(copy.evidenceNote)}</p>` : ''}<ul>${copy.references.map(source => `<li><a href="${escape(source.url)}" target="_blank" rel="noopener noreferrer">${escape(source.title)}</a> · ${escape(source.kind)}<p>${escape(source.citation)} · ${escape(source.role)}</p><p><b>具体发现：</b>${escape(source.finding)}</p><p><b>与这一球的关系：</b>${escape(source.relevance)}</p><p class="report-tip"><b>研究范围：</b>${escape(source.scope)}</p><p><small>原文位置：${escape(source.locator)}</small></p></li>`).join('')}</ul>` : '';
      $('#report-context').textContent = `${file.name} · ${ui.userContextSummary(context)}`;
      $('#report-context-guidance').hidden = context.concern.code === 'UNSPECIFIED';
      $('#report-context-guidance').textContent = ui.userContextGuidance(context);
      $('#report-title').textContent = '本次投篮分析';
      $('.report-header .eyebrow').textContent = '单次投篮 · 实际分析结果';
    }
    function renderDetails() {
      $('#observation-readout').textContent = '点一个帧号，查看这一帧的身体和篮球。';
      const meta = report.metadata, quality = report.ball_trajectory_quality || {};
      const ballCount = fullFrames.filter(frame => frame.selected_ball_observation).length;
      const estimatedPoseCount = fullFrames.filter(frame => frame.pose?.pose_observation_type === 'ESTIMATED_SHORT_GAP').length;
      const poseCount = fullFrames.filter(frame => frame.pose).length - estimatedPoseCount;
      const range = ui.releaseFrameRange(action, identity), view = ui.detectPoseViewContext(action, report.dense_ball_observations?.frames);
      $('.review-stats').innerHTML = `<span>标出了身体位置 <b>${poseCount} / ${meta.frame_count} 帧</b></span>${estimatedPoseCount ? `<span>另有 <b>${estimatedPoseCount} 帧</b> 身体位置由前后画面补出</span>` : ''}<span>${identity ? '看到了投篮的球' : '可能看到了球'} <b>${ballCount} 帧</b></span><span>球离手 <b>${escape(range)}</b></span>`;
      $('#full-slider').max = Math.max(0, fullFrames.length - 1);
      const moments = ui.actionKeyframes(report);
      $('#report-keyframes h3').textContent = range === '未确认' ? '这段拍到的身体动作'
        : moments.every(frame => frame.label.startsWith('动作参考画面')) ? '回看拍到的动作画面' : '准备、下沉、离手与随挥';
      $('#report-keyframes .module-status').textContent = `${moments.length} 个时刻`;
      $('#action-timeline').innerHTML = moments.map(frame => `<button type="button" data-frame="${frame.frame_index}"><b>${escape(frame.label)}</b><small>第 ${frame.frame_index + 1} 帧</small></button>`).join('');
      $('#keyframes-grid').innerHTML = moments.map(frame => `<button class="keyframe-card" type="button" data-frame="${frame.frame_index}"><span class="keyframe-visual"><img src="${escape(frame.dataUrl)}" alt="${escape(frame.label)}原画"></span><span><b>${escape(frame.label)} · 第 ${frame.frame_index + 1} 帧</b><small>${Number(frame.time).toFixed(2)} 秒</small></span></button>`).join('');
      if (range === '未确认') moments.forEach((frame, index) => {
        const box = frame.pose?.bbox_xyxy;
        const visual = $('#keyframes-grid').children[index]?.querySelector('.keyframe-visual');
        const thumbnail = visual?.querySelector('img');
        if (!Array.isArray(box) || box.length !== 4 || !thumbnail) return;
        const source = new Image();
        source.onload = () => {
          const [left, top, right, bottom] = box;
          const bodyHeight = bottom - top;
          if (!(bodyHeight > 0 && right > left)) return;
          const aspect = 1.5;
          let cropHeight = Math.min(source.naturalHeight, Math.max(bodyHeight * 1.25, (right - left) * 1.6 / aspect));
          let cropWidth = cropHeight * aspect;
          if (cropWidth > source.naturalWidth) { cropWidth = source.naturalWidth; cropHeight = cropWidth / aspect; }
          const x = Math.max(0, Math.min(source.naturalWidth - cropWidth, (left + right - cropWidth) / 2));
          const y = Math.max(0, Math.min(source.naturalHeight - cropHeight, (top + bottom - cropHeight) / 2));
          const canvas = document.createElement('canvas');
          canvas.width = 560; canvas.height = Math.round(560 / aspect);
          canvas.getContext('2d').drawImage(source, x, y, cropWidth, cropHeight, 0, 0, canvas.width, canvas.height);
          thumbnail.src = canvas.toDataURL('image/jpeg', .86);
          thumbnail.alt = `${frame.label}局部放大画面`;
          thumbnail.closest('.keyframe-card').querySelector('small').textContent += ' · 局部放大';
        };
        source.src = frame.dataUrl;
      });
      document.querySelectorAll('#action-timeline [data-frame], #keyframes-grid [data-frame]').forEach(button => button.addEventListener('click', () => { stop(); panel('report-action'); showFull(fullFrames.findIndex(frame => frame.frame_index >= Number(button.dataset.frame))); }));
      showFull(0);
      const observed = identity ? fullFrames.filter(frame => frame.selected_ball_observation && frame.frame_index > action.release_frame) : [];
      const points = observed.map(frame => [frame.frame_index, frame.selected_ball_observation.center_x_px, frame.selected_ball_observation.center_y_px]);
      const path = points.map(([frame, x, y], index) => `${index && frame === points[index - 1][0] + (report.dense_ball_observations.scan_stride || 1) ? 'L' : 'M'}${x} ${y}`).join(' ');
      $('.flight-chart svg').setAttribute('viewBox', `0 0 ${meta.width} ${meta.height}`);
      $('.flight-legend').innerHTML = '<span><i class="observed"></i>直接看到的球位</span><span><i class="missing"></i>缺帧处不连线</span>';
      $('#observed-flight-path').setAttribute('d', path); $('#estimated-flight-path').setAttribute('d', '');
      $('#observed-flight-points').innerHTML = points.map(([, x, y]) => `<circle cx="${x}" cy="${y}" r="3" class="flight-point-observed"/>`).join(''); $('#estimated-flight-points').innerHTML = '';
      const flightReady = identity && quality.flight_trajectory_ready && observed.length > 0;
      const measurementReady = identity && report.release_measurement?.publishable === true;
      $('#flight-status-chip').textContent = flightReady ? '可以回看球路' : observed.length ? '拍到部分球路' : '没看清篮球怎么飞';
      $('#flight-headline').textContent = observed.length ? `离手后，直接看到了 ${observed.length} 帧篮球` : '这次没有确认离手后的球路';
      $('#flight-description').textContent = observed.length ? '图中标出看清的球位，缺失处留空。' : '出手后的篮球位置还没看清，暂时画不出球路。';
      $('#flight-facts').innerHTML = `<span><b>${observed.length} 帧</b><small>出手后能看到篮球的画面</small></span>`;
      $('.withheld-box').innerHTML = `<strong>能不能计算球速和出手角度</strong><span>${escape(measurementReady && flightReady ? '测量值见原始记录。' : '本次未测得球速和出手角度。')}</span>`;
      const scope = ui.viewScopeNotice(action, report.dense_ball_observations?.frames, report.camera, identity);
      $('#capture-scope').hidden = !scope; $('#capture-scope').textContent = scope ? `${scope.title}：${scope.detail}` : '';
      $('.limits-list').innerHTML = `<p><strong>这次能看</strong>${escape(scope?.allowed || (identity ? '身体怎么动、球在哪里、球什么时候离手。' : '清楚的身体动作；还没认准投篮的球，所以不判断球路。'))}</p><p><strong>这次看不出</strong>${escape(scope?.withheld || '手指用力、球的转速和三维关节角度。')}</p><small>建议来源：${plan.coachAgent?.applied ? 'AI 整理测量结果' : '自动分析'}，未经真人教练复核。</small>`;
      const rows = [['身体动作看到了多少', `${meta.frame_count} 帧画面里，${poseCount} 帧标出了身体位置。${estimatedPoseCount ? `另有 ${estimatedPoseCount} 帧根据前后画面补出，用虚线显示，关节位置可能有偏差。` : '可以逐帧对照原画面查看标记。'}`], ['从哪个方向拍的', view.status === 'REAR_VIEW' ? '从背面拍，部分动作会被挡住' : view.status === 'FRONT_VIEW' ? '从正面拍，看不清身体前后移动' : report.camera?.view_label || '这个角度有些动作看不清'], ['篮球有没有拍清楚', identity ? `${meta.frame_count} 帧画面里，${ballCount} 帧看到了这次投篮的球` : '还不能确定画面中哪个球属于这次投篮'], ['球什么时候离手', range]];
      $('#quality-list').innerHTML = rows.map(([title, detail]) => `<div class="quality-row"><div><strong>${escape(title)}</strong><small>${escape(detail)}</small></div></div>`).join('');
      $('#pipeline-list').innerHTML = ['固定手机，尽量从投篮手一侧拍', '拍全双脚、身体和篮球', '从准备动作一直拍到落地，一段只留一次投篮'].map(title => `<li class="pass"><strong>${title}</strong></li>`).join('');
      $('#video-info-list').innerHTML = [['时长', `${meta.duration.toFixed(2)} 秒`], ['分辨率', `${meta.width} × ${meta.height}`], ['帧率', `${meta.fps.toFixed(1)} fps`]].map(([term, value]) => `<div><dt>${term}</dt><dd>${value}</dd></div>`).join('');
      $('#technical-facts').innerHTML = [['球什么时候离手', range], ['能不能计算球速', measurementReady && flightReady ? '可以，具体数值见原始数据' : '这次还算不准'], ['怎样看这份建议', '先对照你的画面，再决定是否尝试调整']].map(([label, value]) => `<div><span>${label}</span><b>${escape(value)}</b></div>`).join('');
      $('#observation-timeline').innerHTML = fullFrames.map((frame, index) => `<button type="button" data-index="${index}" class="${frame.selected_ball_observation ? 'observed' : 'missing'}" aria-label="第 ${frame.frame_index + 1} 帧">${frame.frame_index + 1}</button>`).join('');
      $('#observation-timeline').querySelectorAll('button').forEach(button => button.addEventListener('click', () => { const frame = fullFrames[Number(button.dataset.index)]; $('#observation-readout').textContent = `第 ${frame.frame_index + 1} 帧：${frame.selected_ball_observation ? identity ? '看到了这次投篮的球' : '有可能是篮球，但还不能确定' : '没有看清篮球'}；${ui.poseFrameNote(frame)}`; }));
      $('#raw-technical-data').textContent = JSON.stringify({ metadata: meta, p_eye: report.p_eye, action_sequence: action, release_measurement: report.release_measurement }, null, 2);
    }

    $('#start-analysis').addEventListener('click', async () => {
      if (!file || controller) return;
      const previousReport = report;
      coachController?.abort(); coachController = null;
      $('#coach-service-note').hidden = true;
      $('#summary-status').hidden = true;
      $('#file-error').hidden = true;
      if (report) { $('#report-title').textContent = '上次完成的投篮分析'; $('.report-header .eyebrow').textContent = '重新分析中 · 以下为上次结果'; }
      const id = ++runId; controller = new AbortController(); const requestController = controller;
      const timeout = setTimeout(() => requestController.abort(), 960000);
      context = ui.normalizeUserContext({ shot_distance: $('input[name="distance"]:checked').value, concern: $('input[name="goal"]:checked').value });
      setBusy(true); $('#progress-card').hidden = false; $('#progress-title').textContent = '正在分析投篮动作'; $('#progress-percent').textContent = '处理中'; $('#progress-bar').style.width = '35%';
      $('#progress-hint').textContent = '正在查看身体动作和篮球位置。首次分析可能需要几分钟，完成后会自动显示结果。';
      try {
        const body = new FormData(); body.append('file', file);
        const response = await fetch('/api/analyze', { method: 'POST', body, signal: requestController.signal });
        const result = await response.json(); if (!response.ok) throw Error(typeof result.detail === 'string' ? result.detail : `分析服务返回 ${response.status}`);
        if (id !== runId) return;
        report = result; fullFrames = (report.dense_ball_observations?.frames || []).filter(frame => frame.image_data_url);
        action = { ...report.action_sequence, pose_track: report.p_eye?.pose_track };
        identity = ui.ballIdentityStatus(report.p_eye, action) === 'CONFIRMED';
        action.pose_view_context = ui.detectPoseViewContext(action, report.dense_ball_observations?.frames);
        if (identity) {
          action.ball_loading_sequence = ui.detectBallLoadingSequence(action, report.dense_ball_observations?.frames) || action.ball_loading_sequence;
          action.moving_collection_start_frame = ui.detectMovingShotCollectionStart(action, report.dense_ball_observations?.frames);
          action.release_track_consistency = ui.detectReleaseTrackReattachment(action, report.dense_ball_observations?.frames);
        }
        plan = ui.coordinationV2Plan(action, identity);
        const eyeFailed = (report.p_eye?.execution_status || report.p_eye?.status) === 'ERROR_FALLBACK_TO_LEGACY_EYE';
        if (eyeFailed && plan.status !== 'POSE_ONLY') plan = { available: false, status: 'ERROR', headline: '这次视觉分析没有完成', primary: { detail: '分析暂时出错，还没有生成动作建议。' }, drill: '视频仍保留，可以重试分析。' };
        controller = null; $('#progress-card').hidden = true; setBusy(false);
        renderPrimary(); renderDetails(); panel('report-primary'); route('report');
        if (plan.available && identity && !['POSE_ONLY', 'SINGLE_OBSERVATION'].includes(plan.status) && !['moving_shot_context', 'rear_view_context', 'front_view_context', 'timing_context'].includes(plan.primary?.code)) {
          const base = plan, evidence = ui.buildCoachEvidencePackage(report, action, plan, context);
          if (evidence) {
            $('#coach-service-note').hidden = false;
            $('#coach-service-note').textContent = '动作分析已完成，正在整理文字解读。';
            coachController = new AbortController(); const coachRequest = coachController;
            const coachTimeout = setTimeout(() => coachRequest.abort(), 90000);
            try {
              const response = await fetch('/api/coach', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(evidence), signal: coachRequest.signal });
              if (!response.ok) throw Error('Coach response failed');
              const reviewed = ui.applyCoachDecision(base, await response.json());
              if (id === runId) { plan = reviewed; renderPrimary(); $('#coach-service-note').hidden = true; }
            } catch { if (id === runId) $('#coach-service-note').textContent = '动作回放已就绪，文字解读暂时不可用。'; }
            finally { clearTimeout(coachTimeout); if (id === runId) coachController = null; }
          }
        }
      } catch (error) {
        if (id === runId) { $('#file-error').hidden = false; $('#file-error').textContent = error.name === 'AbortError' ? '分析超时。已保留视频，可以重试。' : '这次分析没有完成。视频还在，可以稍后重试。'; if (report && report === previousReport) $('.report-header .eyebrow').textContent = '重试没有完成 · 以下为上次结果'; else report = null; }
      } finally { clearTimeout(timeout); if (id === runId) { controller = null; $('#progress-card').hidden = true; setBusy(false); } }
    });
    function summary() {
      return ui.playerSummary(plan, action, identity, file.name, context);
    }
    const graphicReportButton = document.createElement('button');
    graphicReportButton.type = 'button'; graphicReportButton.className = 'button button-secondary';
    graphicReportButton.textContent = '下载图文报告';
    $('#download-summary').after(graphicReportButton);
    graphicReportButton.addEventListener('click', async () => {
      if (!report) return;
      graphicReportButton.disabled = true; graphicReportButton.textContent = '正在整理画面…';
      try {
        const copy = ui.playerReport(plan);
        const stages = ui.shotStoryboard(action, plan, fullFrames);
        const angles = ui.shotAnalysisAngles(report, action, identity);
        const image = async frame => {
          const response = await fetch(frame.image_data_url);
          if (!response.ok) throw Error('画面已过期');
          const blob = await response.blob();
          return new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = reject; reader.readAsDataURL(blob); });
        };
        const cards = await Promise.all(stages.map(async stage => {
          const selected = [stage.frames[0], stage.frames[Math.floor(stage.frames.length / 2)], stage.frames.at(-1)]
            .filter((frame, index, frames) => frames.findIndex(item => item.frame_index === frame.frame_index) === index);
          const pictures = await Promise.all(selected.map(async frame => `<figure><img src="${escape(await image(frame))}" alt="${escape(stage.title)}，第 ${frame.frame_index + 1} 帧"><figcaption>第 ${frame.frame_index + 1} 帧</figcaption></figure>`));
          return `<article><h3>${escape(stage.title)}</h3><div class="frames">${pictures.join('')}</div><p>${escape(stage.note)}</p></article>`;
        }));
        const angleCards = await Promise.all(angles.map(async item => {
          const selected = ui.angleReportFrames(fullFrames, item);
          const pictures = await Promise.all(selected.map(async frame => `<figure><img src="${escape(await image(frame))}" alt="${escape(item.title)}，第 ${frame.frame_index + 1} 帧"><figcaption>第 ${frame.frame_index + 1} 帧</figcaption></figure>`));
          return `<article class="angle-report"><h3>${escape(item.title)}</h3><div class="frames">${pictures.join('')}</div><p>${escape(item.observation)}</p><small>${escape(item.note)}</small></article>`;
        }));
        const practiceText = ui.referenceSummary(plan);
        const practiceSection = practiceText ? `<section style="white-space:pre-line"><h2>练习与出处</h2>${escape(practiceText)}</section>` : '';
        const otherFindings = ui.supportingSummary(plan);
        const otherSection = otherFindings ? `<section style="white-space:pre-line"><h2>补充观察</h2>${escape(otherFindings)}</section>` : '';
        const html = `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>P-SHOT 投篮报告</title><style>*{box-sizing:border-box}body{margin:0;background:#edf1ee;color:#182921;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}main{max-width:850px;margin:30px auto;padding:38px;background:#fff;border-radius:16px}h1{font-size:32px;line-height:1.3}h2{margin-top:34px}h3{margin:0 0 12px}p{margin:9px 0}article{margin:18px 0;padding:20px;background:#f4f7f5;border-radius:10px}.eyebrow{color:#cb5b35;font-weight:800;letter-spacing:.12em}.frames{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.frames figure{margin:0;background:#14211b;color:#fff;border-radius:7px;overflow:hidden}.frames img{display:block;width:100%;aspect-ratio:16/9;object-fit:contain}.frames figcaption{padding:6px 10px;font-size:11px}small{color:#62736a}button{position:fixed;right:20px;top:20px;padding:10px 14px;border:0;border-radius:6px;background:#205c44;color:#fff;cursor:pointer}@media(max-width:650px){main{margin:0;padding:20px;border-radius:0}.frames{grid-template-columns:1fr}button{position:static;margin:14px}}@media print{body{background:#fff}main{margin:0;padding:10px}button{display:none}}</style></head><body><button onclick="print()">打印 / 保存 PDF</button><main><p class="eyebrow">P-SHOT · 单次投篮</p><h1>${escape(copy.title)}</h1><small>${escape(file?.name || '投篮视频')} · ${escape(new Date().toLocaleString('zh-CN'))}</small><article><h3>这次看到</h3><p>${escape(copy.observation)}</p><h3>下一球</h3><p>${escape(copy.cue)}</p></article>${angleCards.length ? `<h2>这一球的动作关系</h2><p>报告附关键帧，回到分析页可播放片段。</p>${angleCards.join('')}` : ''}<h2>分段关键画面与讲解</h2>${cards.join('')}<h2>判断依据</h2><p>${escape(copy.evidence)}</p><h2>怎么理解</h2><p>${escape(copy.explanation)}</p><h2>这次看不清的地方</h2><p>${escape(ui.coachPresentation(plan).scope)}</p>${otherSection}${practiceSection}</main></body></html>`;
        const url = URL.createObjectURL(new Blob([html], { type: 'text/html;charset=utf-8' }));
        const link = document.createElement('a'); link.href = url;
        link.download = `P-SHOT_${(file?.name || '投篮').replace(/\.[^.]+$/, '').replace(/[^\w\u4e00-\u9fff-]+/g, '_')}_图文报告.html`;
        link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
        announce('图文报告已下载。');
      } catch { announce('画面暂时无法保存，请重新分析后再试。'); }
      finally { graphicReportButton.disabled = false; graphicReportButton.textContent = '下载图文报告'; }
    });
    $('#copy-summary').addEventListener('click', async () => { if (!report) return; const id = runId; try { await navigator.clipboard.writeText(summary()); if (id === runId) announce('摘要已复制。'); } catch { if (id === runId) announce('浏览器不允许复制，请下载摘要。'); } });
    $('#download-summary').addEventListener('click', () => { if (!report) return; const url = URL.createObjectURL(new Blob([summary()], { type: 'text/plain;charset=utf-8' })); const link = document.createElement('a'); link.href = url; link.download = `P-SHOT-${file.name}.txt`; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); });
    panel('report-primary'); route(location.hash.slice(1) || 'analyze'); document.body.dataset.liveReady = 'true'; delete document.documentElement.dataset.liveLoading;
  });
})();
