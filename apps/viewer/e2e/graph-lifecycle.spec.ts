import { test, expect } from '@playwright/test';

test('a hidden graph stops drawing and redraws pending selection when shown', async ({ page }) => {
  await page.addInitScript(() => {
    (window as any).draws = 0;
    const fill = CanvasRenderingContext2D.prototype.fillRect;
    CanvasRenderingContext2D.prototype.fillRect = function (...args) {
      (window as any).draws++;
      return fill.apply(this, args);
    };
  });
  await page.goto('/e2e/fixtures/graph-profile.html?nodes=1800');
  await page.waitForFunction(() => (window as any).__graph?.settled());
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
    (window as any).graphProfile.select(20);
  });
  const hidden = await page.evaluate(() => (window as any).draws);
  await page.waitForTimeout(200);
  expect(await page.evaluate(() => (window as any).draws)).toBe(hidden);
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'visible' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await expect.poll(() => page.evaluate(() => (window as any).draws)).toBeGreaterThan(hidden);
});
