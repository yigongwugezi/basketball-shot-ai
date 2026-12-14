const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

(async () => {
  const root = process.env.P_SHOT_TEST_OUTPUT || 'local/reviews/eye_v26_trial_20261012/studio_review';
  const video = process.env.P_SHOT_TEST_VIDEO || 'local/data/video_library/02_待处理的单次投篮视频/BV1oh4y1Q7RT_P01_C062.mp4';
  assert.ok(fs.existsSync(video), 'Set P_SHOT_TEST_VIDEO to an existing shot video');
  fs.mkdirSync(root, { recursive: true });
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
  const errors = []; const writes = []; let analysis = null, coachDone = false, coachStatus = null;
  page.on('pageerror', error => { errors.push(error.message); console.error('Browser error:', error.message); });
  page.on('response', async response => {
    if (response.url().endsWith('/api/analyze') && response.ok()) {
      analysis = await response.json(); fs.writeFileSync(path.join(root, 'analysis.json'), JSON.stringify(analysis));
      console.log('Real browser upload returned HTTP 200');
    }
    if (response.url().endsWith('/api/coach')) {
      coachStatus = response.status();
      fs.writeFileSync(path.join(root, 'coach.json'), JSON.stringify({status:coachStatus,body:await response.text()}));
      coachDone = true;
    }
  });
  try {
    await page.goto('http://127.0.0.1:8021/next/#analyze');
    await page.waitForFunction(() => document.body.dataset.liveReady === 'true');
    await page.locator('#video-file').setInputFiles(video);
    await page.locator('#start-analysis').click();
    await page.waitForURL('**/#report', { timeout: 400000 });
    for (let i = 0; i < 95 && !coachDone; i++) await page.waitForTimeout(1000);
    await page.waitForTimeout(500);
    assert.ok(analysis);
    assert.equal(coachStatus, 200, 'Actual coach request must succeed; an action report alone cannot validate this integration');
    assert.equal(analysis.p_eye.status, 'V3_APPLIED');
    assert.equal(await page.locator('.finding-card h2').textContent(), '手举高后，身体还在下蹲');
    assert.match(await page.locator('.finding-observation span').textContent(), /先.*接着.*最后/);
    assert.equal(await page.locator('#live-evidence').evaluate(canvas => canvas.width > 0 && canvas.dataset.frame !== undefined), true);
    assert.equal(await page.locator('.scenario-preview').isVisible(), false);
    assert.equal(await page.locator('details.finding-explanation, #supporting-grid details, details.metric-disclosure').count(), 0);
    assert.equal(await page.locator('.finding-explanation .conditional-note').isVisible(), true);
    assert.equal(await page.locator('#result-withheld').isVisible(), true);
    assert.equal(await page.locator('#metric-grid .evidence-text').isVisible(), true);
    assert.equal(await page.locator('.limits-list').isVisible(), true);
    assert.ok(await page.locator('.mini-evidence canvas').count() >= 3);
    await page.waitForFunction(() => [...document.querySelectorAll('.mini-evidence canvas')].every(canvas => canvas.dataset.frame !== undefined));
    const mini = page.locator('.mini-evidence').first();
    const firstMiniFrame = await mini.locator('canvas').getAttribute('data-frame');
    await mini.locator('[data-mini="next"]').click();
    await page.waitForFunction(previous => {
      const frame = document.querySelector('.mini-evidence canvas')?.dataset.frame;
      return frame !== undefined && frame !== previous;
    }, firstMiniFrame, { timeout: 5000 });
    assert.notEqual(await mini.locator('canvas').getAttribute('data-frame'), firstMiniFrame);
    await mini.locator('[data-mini="play"]').click();
    assert.equal(await mini.locator('[data-mini="play"]').getAttribute('aria-pressed'), 'true');
    await mini.locator('[data-mini="play"]').click();
    assert.equal(await mini.locator('[data-mini="play"]').getAttribute('aria-pressed'), 'false');
    assert.match(await page.locator('#supporting-grid').textContent(), /球举起来后，又落下去一次/);
    const landingEvidence = page.locator('.live-supporting-card').filter({ hasText: '落地后的短时间比较稳定' }).locator('.mini-evidence canvas');
    assert.equal(await landingEvidence.getAttribute('data-frame'), '75');
    const followEvidence = page.locator('.live-supporting-card').filter({ hasText: '随挥保持得不错' }).locator('.mini-evidence canvas');
    assert.equal(await followEvidence.getAttribute('data-frame'), '72');
    await page.locator('#evidence-next').click();
    await page.waitForTimeout(200);
    assert.ok(Number(await page.locator('#frame-slider').inputValue()) > 0);
    for (const width of [1440, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      await page.locator('[data-report-target="report-primary"]').click();
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `overflow ${width}`);
      if (width !== 320) { await page.evaluate(() => { document.activeElement.blur(); window.scrollTo(0, 0); }); await page.screenshot({ path: path.join(root, `report-${width}.png`), fullPage: true }); }
      for (const target of ['report-action', 'report-flight', 'report-keyframes', 'report-quality', 'report-technical']) {
        await page.locator(`[data-report-target="${target}"]`).click();
        assert.equal(await page.locator(`[role="tabpanel"]:visible`).count(), 1);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${target} overflow ${width}`);
      }
    }
    await page.setViewportSize({ width: 1440, height: 1000 });
    await page.locator('[data-report-target="report-keyframes"]').click();
    assert.match(await page.locator('.keyframe-card').last().textContent(), /落地 · 第 76 帧/);
    await page.locator('.keyframe-card').nth(2).click();
    assert.equal(await page.locator('#report-action').isVisible(), true);
    assert.equal(await page.locator('#full-speed').inputValue(), '0.5');
    await page.locator('#full-speed').selectOption('1');
    assert.equal(await page.locator('#evidence-speed').inputValue(), '0.5');
    assert.notEqual(await page.locator('#full-play').evaluate(button => getComputedStyle(button).color), 'rgb(255, 255, 255)', 'Full replay controls need dark text on the light panel');
    await page.locator('#full-play').click(); await page.waitForTimeout(300); await page.locator('#full-play').click();
    await page.locator('[data-report-target="report-primary"]').click();
    const sections = [];
    for (const target of ['report-primary', 'report-action', 'report-flight', 'report-keyframes', 'report-quality', 'report-technical']) {
      await page.locator(`[data-report-target="${target}"]`).click();
      sections.push(await page.locator(target === 'report-primary' ? '[data-view="report"]' : `#${target}`).innerText());
    }
    fs.writeFileSync(path.join(root, 'all_report_text.txt'), sections.join('\n\n'));
    assert.doesNotMatch(sections.join('\n'), /关键时序|逐项核对|反向重启|当前资格|按测量资格|有效观测数|尚未形成判断|有姿态记录|篮球身份|采样帧|V3_APPLIED/, 'Player report must not expose system-record copy');
    const downloadPromise = page.waitForEvent('download'); await page.locator('#download-summary').click();
    const download = await downloadPromise; await download.saveAs(path.join(root, 'summary.txt'));
    assert.match(fs.readFileSync(path.join(root, 'summary.txt'), 'utf8'), /第 68～70 帧/);
    assert.deepEqual(errors, []);
    // A transport failure must keep the selected video and allow retry, not display a fake report.
    await page.locator('#result-next').click();
    await page.route('**/api/analyze', route => route.fulfill({ status: 503, contentType: 'application/json', body: '{"detail":"test service unavailable"}' }));
    await page.locator('#start-analysis').click();
    await page.waitForFunction(() => !document.querySelector('#file-error').hidden);
    assert.equal(await page.locator('#file-error').textContent(), '这次分析没有完成。视频还在，可以稍后重试。');
    assert.doesNotMatch(await page.locator('#file-error').textContent(), /test service unavailable/);
    assert.equal(await page.locator('#start-analysis').isEnabled(), true);
    assert.ok(await page.locator('#video-preview').getAttribute('src'));
    await page.unroute('**/api/analyze');
    console.log('Live studio checks passed: real upload, visible explanation/scope/evidence, all supporting findings, mini evidence playback, tabs, 3 widths, summary, service failure.');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
