import { test, expect } from '@playwright/test';

test('a hidden graph stops drawing, and draws what was picked meanwhile when it is shown again', async ({ page }) => {
  await page.addInitScript(() => {
    (window as any).draws = 0;
    const fill = CanvasRenderingContext2D.prototype.fillRect;
    CanvasRenderingContext2D.prototype.fillRect = function (...args) {
      (window as any).draws++;
      return fill.apply(this, args);
    };
  });
  const see = (state: 'hidden' | 'visible') =>
    page.evaluate((s) => {
      Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => s });
      document.dispatchEvent(new Event('visibilitychange'));
    }, state);
  const draws = () => page.evaluate(() => (window as any).draws as number);
  await page.goto('/');
  await page.waitForFunction(() => (window as any).__graph?.settled(), null, { timeout: 20_000 });
  expect(await draws()).toBeGreaterThan(0);
  await see('hidden');
  const before = await draws();
  await page.getByRole('tree', { name: 'Notes' }).getByRole('treeitem', { name: '2026-10-20' }).click();
  await expect(page.getByTestId('note').getByRole('heading', { level: 1 })).toHaveText('2026-10-20');
  await page.waitForTimeout(200);
  expect(await draws()).toBe(before);
  await see('visible');
  await expect.poll(draws).toBeGreaterThan(before);
});
