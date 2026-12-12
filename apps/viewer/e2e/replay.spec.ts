import { test, expect, type Page } from '@playwright/test';

const id = 'mo_scan_20261021_181540';

async function syntheticScan(page: Page, fail = false) {
  // Two real WebGL projections of a synthetic red then blue wall. No user's scan enters CI.
  const data = await page.evaluate(() => {
    function image(w: number, h: number, fill: string) {
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d')!;
      ctx.fillStyle = fill;
      ctx.fillRect(0, 0, w, h);
      return canvas.toDataURL().split(',')[1];
    }
    return [image(64, 8, 'rgb(15,160,6)'), image(32, 32, 'red'), image(32, 32, 'blue')]; // 4000 mm, supported
  });
  await page.route('**/moment/' + id + '?*', async route => {
    const response = await route.fetch();
    const json = await response.json();
    json.replay = {
      moment: id, revision: 'a'.repeat(32), depth_source: 'model', width: 8, height: 8,
      frames: [0, 1].map(i => ({
        frame: i, t: 10 * i, position: [0, 0, -i], up: [0, 0.96, 0.28], forward: [0, 0.28, -0.96],
        fx: 1, fy: 1, cx: 0.5, cy: 0.5, lift_m: 0.35,
      })),
    };
    await route.fulfill({ response, json });
  });
  await page.route('**/replay/**', route => {
    const name = route.request().url().split('/').pop()!;
    const i = ['grid.png', '00000.jpg', '00001.jpg'].indexOf(name);
    if (i < 0 || (fail && i === 1)) return route.fulfill({ status: 404 });
    return route.fulfill({ contentType: 'image/png', body: Buffer.from(data[i], 'base64') });
  });
  await page.goto('/?date=2026-10-21');
  await page.getByRole('button', { name: /Outdoors/ }).first().click();
}

test('replay projects pixels, follows, orbits, rests and releases its scene', async ({ page }) => {
  await syntheticScan(page);
  const stage = page.getByTestId('scan-stage');
  const view = stage.getByTestId('replay-view');
  await expect(view).toHaveAttribute('data-state', 'ready');
  await expect(stage.getByTestId('scan-caption')).toContainText('estimated depth');
  await expect(stage.getByTestId('scan-caption')).toContainText(/Scan \d\d:\d\d:\d\d–\d\d:\d\d:\d\d/);
  const height = () => page.evaluate(() => (window as any).__replay.camera.position.y);
  const draws = () => page.evaluate(() => (window as any).__replay.frames);
  await expect.poll(height).toBeCloseTo(0.35);
  const center = await view.locator('canvas').evaluate((canvas: HTMLCanvasElement) => {
    const gl = canvas.getContext('webgl2')!;
    const pixel = new Uint8Array(4);
    gl.readPixels(canvas.width >> 1, canvas.height >> 1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    return [...pixel];
  });
  expect([center[0], center[2]].sort((a, b) => a - b)).toEqual([0, 255]);
  await stage.getByRole('button', { name: 'Eye level' }).click();
  await expect.poll(height).toBeCloseTo(0);
  const mode = () => page.evaluate(() => (window as any).__replay.stats.mode);
  const cached = () => page.evaluate(() => (window as any).__replay.stats.cachedPhotos);
  const settled = () => page.evaluate(() => (window as any).__replay.settled);
  await stage.getByRole('button', { name: 'Live', exact: true }).click();
  await expect(view).toHaveAttribute('data-mode', 'past');
  await expect.poll(mode).toBe('past');
  await expect.poll(cached).toBe(1);
  await stage.getByRole('button', { name: '+0.5s', exact: true }).click();
  await expect(view).toHaveAttribute('data-mode', 'buffered-fill');
  await expect.poll(mode).toBe('buffered-fill');
  await stage.getByRole('button', { name: 'Full', exact: true }).click();
  await expect(view).toHaveAttribute('data-mode', 'offline');
  await expect.poll(mode).toBe('offline');
  await expect.poll(settled).toBe(true);
  await expect.poll(cached).toBe(2);
  const idle = await draws();
  await page.waitForTimeout(250);
  expect(await draws()).toBe(idle);
  await view.click();
  await stage.getByRole('button', { name: 'Follow the walk' }).click();
  await page.getByRole('button', { name: 'Diorama', exact: true }).click();
  await expect.poll(() => page.evaluate(() => Boolean((window as any).__replay))).toBe(false);
});

test('a missing replay image stays explicit and the video remains available', async ({ page }) => {
  await syntheticScan(page, true);
  const stage = page.getByTestId('scan-stage');
  await expect(stage.getByTestId('scan-caption')).toContainText('3D replay unavailable');
  await expect(stage.locator('canvas')).toHaveCount(0);
  await stage.getByRole('button', { name: 'Video and scenes' }).click();
  await expect(page.getByRole('dialog').locator('video')).toBeVisible();
  await expect(page.getByRole('dialog').getByText('3D replay unavailable')).toBeVisible();
});
