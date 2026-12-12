// Browser half of benchmark_scan_replay.py. Only the source pack is visible to the renderer.
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createServer } from 'vite';
import { chromium } from 'playwright';

const [folder, out] = process.argv.slice(2);
const { manifest, targets } = JSON.parse(await readFile(join(folder, 'input.json')));
const server = await createServer({ root: 'apps/viewer', server: { host: '127.0.0.1', port: 0, strictPort: false } });
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ channel: 'chromium', args: ['--force_high_performance_gpu', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  await page.route('**/bench.html', route => route.fulfill({ contentType: 'text/html', body: '<div id="view"></div>' }));
  await page.route(/\/sample\/(single|multi)\/(\d{5}\.jpg|grid\.png)$/, route => {
    const [, mode, file] = new URL(route.request().url()).pathname.split('/').slice(1);
    const source = mode === 'single' && file === 'grid.png' ? 'single.png' : file;
    return route.fulfill({ path: join(folder, source) });
  });
  await page.goto(server.resolvedUrls.local[0] + 'bench.html');
  for (const mode of ['single', 'multi', 'raised']) {
    await page.evaluate(async ({ manifest, mode }) => {
      const { openReplay } = await import('/src/lib/replay.ts');
      const { SceneResources } = await import('/src/lib/sceneResources.ts');
      const host = document.querySelector('#view');
      host.style.width = manifest.width * 3 + 'px';
      host.style.height = manifest.height * 3 + 'px';
      window.time = 0;
      window.owner = new SceneResources();
      window.live = await openReplay(host, manifest, '/sample/' + mode + '/',
        { clock: () => window.time, following: false, elevated: false }, window.owner,
        () => { throw new Error('Could not load benchmark assets'); });
    }, { manifest, mode: mode === 'raised' ? 'multi' : mode });
    await page.waitForFunction(() => window.live.settled);
    for (const target of targets) {
      // Use the held-out calibration only to set the query pose and projection.
      await page.evaluate(({ f, raised }) => {
        const { camera, controls } = window.live;
        camera.position.fromArray(f.position);
        if (raised) camera.position.y += 0.5;
        camera.up.fromArray(f.up);
        camera.lookAt(controls.target.fromArray(f.forward).add(camera.position));
        const near = camera.near;
        camera.projectionMatrix.makePerspective(-near * f.cx/f.fx, near * (1-f.cx)/f.fx,
          near * f.cy/f.fy, -near * (1-f.cy)/f.fy, near, camera.far);
        camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
        window.time = f.t;
        controls.dispatchEvent({ type: 'change' });
      }, { f: target, raised: mode === 'raised' });
      await page.waitForFunction(() => window.live.settled);
      const png = await page.evaluate(() => document.querySelector('canvas').toDataURL().split(',')[1]);
      await writeFile(join(out, target.frame + '-' + mode + '.png'), Buffer.from(png, 'base64'));
    }
    const renderer = await page.evaluate(() => {
      const gl = document.querySelector('canvas').getContext('webgl2');
      const info = gl.getExtension('WEBGL_debug_renderer_info');
      const name = info && gl.getParameter(info.UNMASKED_RENDERER_WEBGL);
      window.owner.dispose();
      return name;
    });
    if (errors.length) throw new Error(errors.join('\n'));
    await writeFile(join(out, 'renderer.json'), JSON.stringify({ browser: browser.version(), renderer }));
  }
} finally {
  await browser?.close();
  await server.close();
}
