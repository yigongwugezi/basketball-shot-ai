const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const path = require('node:path');

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.BROWSER_EXECUTABLE });
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, reducedMotion: 'reduce' });
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:4173/#analyze');
    await page.screenshot({ path: path.join(__dirname, 'artifacts/studio-upload-desktop.png'), fullPage: true, animations: 'disabled' });
    await page.locator('#video-file').setInputFiles({ name: 'invalid.txt', mimeType: 'text/plain', buffer: Buffer.from('test') });
    assert.equal(await page.locator('#file-error').isVisible(), true);
    assert.equal(await page.locator('#start-analysis').isDisabled(), true);
    await page.locator('#video-file').setInputFiles({ name: 'shot.mp4', mimeType: 'video/mp4', buffer: Buffer.from('preview-error-fixture') });
    assert.equal(await page.locator('#video-preview').isVisible(), true);
    assert.match(await page.locator('#video-preview').getAttribute('src'), /^blob:/);
    await page.locator('#remove-file').click();
    assert.equal(await page.locator('#video-preview').getAttribute('src'), null);
    await page.locator('#demo-file').click();
    assert.equal(await page.locator('#file-error').isVisible(), false);
    await page.locator('#remove-file').click();
    assert.equal(await page.locator('#start-analysis').isDisabled(), true);
    await page.locator('#demo-file').click();
    await page.locator('#start-analysis').click();
    await page.locator('#cancel-analysis').click();
    await page.waitForTimeout(3300);
    assert.equal(new URL(page.url()).hash, '#analyze');
    assert.equal(await page.locator('#progress-card').isVisible(), false);
    await page.screenshot({ path: path.join(__dirname, 'artifacts/optimized-analyze-desktop.png'), fullPage: true });
    await page.locator('#start-analysis').click();
    await page.waitForURL('**/#report');
    assert.equal(await page.locator('.report-disclosure[open]').count(), 0);
    await page.locator('[data-report-target="report-keyframes"]').click();
    await page.locator('.keyframe-card').first().click();
    assert.equal(await page.locator('#report-action').isVisible(), true);
    assert.equal(await page.locator('#report-keyframes').isVisible(), false);
    await page.locator('[data-report-target="report-action"]').press('ArrowRight');
    assert.equal(await page.locator('#report-flight').isVisible(), true);
    assert.equal(await page.locator('#report-action').isVisible(), false);
    await page.locator('#play-evidence').click();
    assert.equal(await page.locator('#play-evidence').getAttribute('aria-pressed'), 'true');
    await page.locator('.sidebar [data-route="library"]').click();
    assert.equal(await page.locator('#play-evidence').getAttribute('aria-pressed'), 'false');
    await page.locator('#library-search').fill('不存在');
    assert.equal(await page.locator('#record-count').textContent(), '0 条');
    await page.goBack();
    assert.equal(await page.locator('[data-view="report"]').isVisible(), true);
    await page.evaluate(() => { navigator.clipboard.writeText = async () => {}; });
    await page.locator('#copy-summary').click();
    assert.equal(await page.locator('#copy-summary').textContent(), '已复制');
    await page.waitForTimeout(1600);
    assert.equal(await page.locator('#copy-summary').textContent(), '复制摘要');
    await page.locator('.scenario-preview summary').click();
    for (const key of ['maintain', 'partial', 'pose', 'context', 'retake', 'error', 'finding']) {
      await page.locator(`[data-scenario="${key}"]`).click();
      assert.equal(await page.locator('.evidence-card').isVisible(), key === 'finding');
      assert.equal(await page.locator('#report-more').evaluate(el => el.hidden), key !== 'finding');
      assert.equal(await page.locator('#state-evidence').isVisible(), key !== 'finding');
      if (key === 'error') assert.match(await page.locator('#result-next').textContent(), /重试/);
    }
    await page.locator('[data-scenario="retake"]').click();
    await page.screenshot({ path: path.join(__dirname, 'artifacts/aligned-retake-desktop.png'), fullPage: true, animations: 'disabled' });
    const downloadPromise = page.waitForEvent('download');
    await page.locator('#download-summary').click();
    const download = await downloadPromise;
    assert.match(download.suggestedFilename(), /摘要\.txt$/);
    const stream = await download.createReadStream();
    const chunks = [];
    for await (const chunk of stream) chunks.push(chunk);
    const summary = Buffer.concat(chunks).toString('utf8');
    assert.match(summary, /人物太小/);
    assert.doesNotMatch(summary, /先开始屈膝/);
    await page.locator('[data-scenario="finding"]').click();
    for (const width of [1440, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      for (const route of ['home', 'analyze', 'report', 'library']) {
        await page.goto(`http://127.0.0.1:4173/#${route}`);
        await page.evaluate(() => document.fonts.ready);
        await page.evaluate(() => document.querySelectorAll('.report-disclosure, #report-more, .scenario-preview').forEach(el => { el.open = false; }));
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${route} overflows at ${width}px`);
        if (width === 1440 || width === 390) await page.screenshot({ path: path.join(__dirname, `artifacts/optimized-${route}-${width}.png`), fullPage: true, animations: 'disabled' });
      }
      await page.goto('http://127.0.0.1:4173/#report');
      for (const target of ['report-primary', 'report-action', 'report-flight', 'report-keyframes', 'report-quality', 'report-technical']) {
        await page.locator(`[data-report-target="${target}"]`).click();
        const controlled = await page.locator(`[data-report-target="${target}"]`).getAttribute('aria-controls');
        assert.equal(await page.locator(`#${controlled}`).isVisible(), true);
        assert.equal(await page.locator('[role="tabpanel"]:visible').count(), 1);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${target} overflows at ${width}px`);
      }
      await page.locator('.scenario-preview').evaluate(el => { el.open = true; });
      for (const key of ['maintain', 'partial', 'pose', 'context', 'retake', 'error']) {
        await page.locator(`[data-scenario="${key}"]`).click();
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `${key} overflows at ${width}px`);
      }
      if (width === 390) await page.screenshot({ path: path.join(__dirname, 'artifacts/aligned-error-mobile.png'), fullPage: true, animations: 'disabled' });
      await page.locator('[data-scenario="finding"]').click();
    }
    assert.deepEqual(errors, []);
    console.log('Browser checks passed: upload feedback, remove, cancel, report navigation, playback, history, clipboard, filtering; four viewport widths.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
