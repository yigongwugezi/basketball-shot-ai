// Replay saved analysis responses to check presentation without rerunning vision.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const root = path.resolve(__dirname, '..');
const output = process.env.P_SHOT_TEST_OUTPUT || path.join(root, 'shot-analyzer-next/artifacts/analysis-angles');
const framesRoot = process.env.P_SHOT_REPLAY_FRAMES || path.resolve(root, '../p-shot-ui-update-demo-20261020/frames');
const cases = [
  ['C062', 'local/reviews/eye_v26_trial_20261012/studio_review/analysis.json', 'local/data/video_library/02_待处理的单次投篮视频/BV1oh4y1Q7RT_P01_C062.mp4'],
  ['C030', 'local/reviews/demo_diversity_20261015/live/C030/analysis.json', 'local/data/video_library/02_待处理的单次投篮视频/BV1Bb411P717_P01_C030.mp4'],
].map(([name, file, video]) => {
  const report = JSON.parse(fs.readFileSync(file, 'utf8'));
  return { name, report, video, media: report.dense_ball_observations.frames[0].image_data_url.split('/frame/')[0] };
});
const mime = { '.html': 'text/html', '.js': 'application/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png' };
const forbidden = /关键时序已逐项核对|反向重启|当前资格|按测量资格|有效观测数|尚未形成判断|V3_APPLIED/;

(async () => {
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ channel: 'msedge', headless: true });
  try {
    for (const modern of [true, false]) {
      const label = modern ? 'next' : 'legacy';
      const context = await browser.newContext({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce', acceptDownloads: true });
      const page = await context.newPage();
      const errors = []; let index = 0, frameRequests = 0;
      page.on('pageerror', error => errors.push(error.message));
      await page.route('**/*', async route => {
        const url = new URL(route.request().url());
        if (url.pathname === '/api/analyze') return route.fulfill({ json: cases[Math.min(index++, 1)].report });
        if (url.pathname === '/api/coach') return route.fulfill({ status: 503, json: { detail: 'Saved-response replay; no coach call' } });
        if (url.pathname === '/api/health') return route.fulfill({ json: { ok: true } });
        const item = cases.find(item => url.pathname.startsWith(item.media + '/frame/'));
        if (item) {
          frameRequests++;
          const frame = Number(url.pathname.match(/\/frame\/(\d+)\.jpg$/)?.[1]);
          const file = path.join(framesRoot, item.name, `frame_${String(frame).padStart(4, '0')}.jpg`);
          return route.fulfill({ contentType: 'image/jpeg', body: fs.readFileSync(file) });
        }
        const relative = url.pathname === '/next/' ? 'shot-analyzer-next/index.html'
          : url.pathname.startsWith('/next/') ? `shot-analyzer-next/${url.pathname.slice(6)}`
          : `shot-analyzer-prototype/${url.pathname.slice(1) || 'index.html'}`;
        const file = path.resolve(root, relative);
        if (!file.startsWith(root + path.sep) || !fs.existsSync(file)) return route.fulfill({ status: 404, body: 'Not found' });
        return route.fulfill({ contentType: mime[path.extname(file)] || 'application/octet-stream', body: fs.readFileSync(file) });
      });
      await page.goto(`http://replay/${modern ? 'next/#analyze' : ''}`);
      if (modern) await page.waitForFunction(() => document.body.dataset.liveReady === 'true');
      if (modern) {
        await page.locator('.optional-context summary').click();
        assert.equal(await page.locator('input[name="distance"]').count(), 3);
        await page.locator('input[name="distance"][value="THREE_POINT"]').check();
        assert.equal(await page.locator('input[name="distance"]:checked').inputValue(), 'THREE_POINT');
        await page.locator('input[name="distance"][value="UNKNOWN"]').check();
        await page.locator('.optional-context summary').click();
        for (const width of [1440, 390]) {
          await page.setViewportSize({ width, height: 1000 });
          await page.locator('.analyze-layout').screenshot({ path: path.join(output, `next-upload-${width}.png`) });
        }
        await page.setViewportSize({ width: 1440, height: 1000 });
      }
      await page.locator(modern ? '#video-file' : '#videoInput').setInputFiles(cases[0].video);
      await page.locator(modern ? '#start-analysis' : '#analyzeButton').click();
      await page.locator('#shot-analysis-angles').waitFor({ state: 'visible' });
      const cards = page.locator('#shot-analysis-angles');
      assert.equal(await cards.locator('article').count(), 5);
      await page.waitForFunction(() => [...document.querySelectorAll('[data-angle-clip] canvas')].length === 5 && [...document.querySelectorAll('[data-angle-clip] canvas')].every(canvas => canvas.dataset.frame));
      if (modern) {
        assert.equal(await page.locator('.optional-context').getAttribute('open'), null);
        assert.equal(await page.locator('input[name="distance"]:checked').inputValue(), 'UNKNOWN');
        await page.locator('#evidence-toggle').scrollIntoViewIfNeeded();
        const before = frameRequests;
        await page.locator('#evidence-toggle').click();
        await page.waitForFunction(() => document.querySelector('#live-evidence').dataset.frame !== undefined && document.querySelector('video[hidden]')?.currentTime > 0);
        await page.waitForTimeout(220);
        assert.equal(await page.locator('#play-evidence').isVisible(), false);
        assert.equal(await page.locator('#live-evidence').getAttribute('data-loading'), null);
        assert.equal(frameRequests, before, 'continuous video playback must not fetch JPEGs');
        await page.locator('.evidence-card').screenshot({ path: path.join(output, 'next-continuous-playing.png') });
        await page.evaluate(() => { if (document.querySelector('#play-evidence').getAttribute('aria-pressed') === 'true') document.querySelector('#evidence-toggle').click(); });
        assert.equal(await page.locator('#play-evidence').isVisible(), true);
        assert.equal(await page.locator('video[hidden]').count(), 0, 'decoder released on pause');
        await page.locator('#evidence-next').click();
        await page.waitForFunction(() => !document.querySelector('#live-evidence').dataset.loading);
      }
      const clips = cards.locator('[data-angle-clip]');
      assert.deepEqual(await clips.locator('canvas').evaluateAll(nodes => nodes.map(node => Number(node.dataset.frame))), [47, 39, 47, 57, 61]);
      const next = modern ? '[data-mini="next"]' : '[data-inline="next"]';
      const play = modern ? '[data-mini="play"]' : '[data-inline="play"]';
      await clips.first().locator(next).click();
      await page.waitForFunction(() => document.querySelector('[data-angle-clip="0"] canvas')?.dataset.frame === '48');
      assert.equal(await clips.nth(1).locator('canvas').getAttribute('data-frame'), '39');
      await clips.first().locator(play).click();
      await page.waitForFunction(() => Number(document.querySelector('[data-angle-clip="0"] canvas')?.dataset.frame) > 48);
      await clips.nth(1).locator(play).click();
      assert.equal(await clips.first().locator(play).getAttribute('aria-pressed'), 'false');
      await clips.nth(1).locator('select').selectOption('1');
      assert.equal(await clips.nth(1).locator(play).getAttribute('aria-pressed'), 'false');
      const copy = await cards.innerText();
      assert.match(copy, /最低点的球位/); assert.match(copy, /鼻尖上方/);
      assert.doesNotMatch(copy, forbidden);
      const target = await cards.locator('[data-angle-frame]').first().getAttribute('data-angle-frame');
      await cards.locator('[data-angle-frame]').first().click();
      const canvas = modern ? '#live-full' : '#processedReviewCanvas';
      await page.waitForFunction(({ canvas, target }) => document.querySelector(canvas)?.dataset.frame === target, { canvas, target });
      const reportText = [];
      for (const width of [1440, 390]) {
        await page.setViewportSize({ width, height: 1000 });
        if (modern) await page.locator('[data-report-target="report-primary"]').click();
        await cards.scrollIntoViewIfNeeded();
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${label} overflow ${width}`);
        await cards.locator('article').first().screenshot({ path: path.join(output, `${label}-${width}.png`) });
        const nav = modern ? '[data-report-target]' : '[data-result-target]';
        for (const button of await page.locator(nav).all()) {
          await button.click();
          assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${label} tab overflow ${width}`);
          reportText.push(await page.locator(modern ? '[data-view="report"]' : '#results').innerText());
        }
      }
      assert.doesNotMatch(reportText.join('\n'), forbidden);
      fs.writeFileSync(path.join(output, `${label}-tabs.txt`), reportText.join('\n\n'));
      if (modern) await page.locator('[data-report-target="report-primary"]').click();
      await page.evaluate(() => { window.copiedSummary = ''; Object.defineProperty(navigator, 'clipboard', { value: { writeText: async text => { window.copiedSummary = text; } }, configurable: true }); });
      await page.locator(modern ? '#copy-summary' : '#copySummaryButton').click();
      assert.match(await page.evaluate(() => window.copiedSummary), /最低点的球位/);
      const downloadEvent = page.waitForEvent('download');
      await page.getByRole('button', { name: modern ? '下载图文报告' : '导出报告', exact: true }).click();
      const download = await downloadEvent;
      const exportPath = path.join(output, `${label}-report.html`);
      await download.saveAs(exportPath);
      assert.match(fs.readFileSync(exportPath, 'utf8'), /最低点的球位/);
      assert.deepEqual(await page.evaluate(html => [...new DOMParser().parseFromString(html, 'text/html').querySelectorAll('.angle-report')].map(card => card.querySelectorAll('img').length), fs.readFileSync(exportPath, 'utf8')), [3, 3, 3, 3, 3]);
      await page.locator(modern ? '#result-next' : '#analyzeAnotherButton').click();
      await page.locator(modern ? '#video-file' : '#videoInput').setInputFiles(cases[1].video);
      await page.locator(modern ? '#start-analysis' : '#analyzeButton').click();
      await page.waitForFunction(() => document.querySelector('#shot-analysis-angles')?.textContent.includes('肩膀以下'));
      assert.equal(await page.locator('.shot-session-summary').isVisible(), false);
      assert.equal(index, 2); assert.deepEqual(errors, []);
      await context.close();
      console.log(`${label}: angle cards, frame link, desktop/mobile tabs, copy, export, multi-shot hidden PASS`);
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
