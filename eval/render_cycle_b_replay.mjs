// Render Cycle B replay modes (past, buffered, buffered-fill, buffered-guarded, offline)
// from a SINGLE prefix-bits234 manifest via the real apps/viewer/src/lib/replay.ts WebGL engine.
// Also enforces zero future-frame HTTP requests in past mode and captures runtime & cache memory stats.
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { createServer } from 'vite';
import { chromium } from '@playwright/test';

const folder = process.argv[2];
const spec = JSON.parse(await readFile(join(folder, 'spec.json'), 'utf8'));
const { manifest, queries, modes, rises = [0, 0.5], lookaheadMs = 500 } = spec;

const server = await createServer({ root: 'apps/viewer', server: { host: '127.0.0.1', port: 0 } });
let browser;
try {
  await server.listen();
  browser = await chromium.launch({
    channel: 'chromium',
    args: ['--force_high_performance_gpu', '--enable-unsafe-swiftshader'],
  });
  const errors = [];
  const page = await browser.newPage();
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });

  // Track the highest photo index requested during strict past mode to prove zero future leakage.
  let strictCap = null;
  const leakViolations = [];

  await page.route('**/cycle-b.html', (route) =>
    route.fulfill({ contentType: 'text/html', body: '<div id="view"></div>' }),
  );
  await page.route(/\/replay\/(\d{5}\.jpg|grid\.png)$/, (route) => {
    const file = new URL(route.request().url()).pathname.split('/').pop();
    if (strictCap !== null && file !== 'grid.png') {
      const idx = Number(file.slice(0, 5));
      if (idx > strictCap) {
        leakViolations.push({ file, idx, strictCap });
        return route.abort();
      }
    }
    return route.fulfill({ path: join(folder, file) });
  });

  await page.goto(server.resolvedUrls.local[0] + 'cycle-b.html');

  const gpu = await page.evaluate(async ({ manifest, lookaheadMs }) => {
    const { openReplay } = await import('/src/lib/replay.ts');
    const { SceneResources } = await import('/src/lib/sceneResources.ts');
    const host = document.querySelector('#view');
    host.style.width = manifest.width * 3 + 'px';
    host.style.height = manifest.height * 3 + 'px';
    window.__owner = new SceneResources();
    window.__input = {
      clock: () => window.__time,
      following: false,
      elevated: false,
      mode: 'past',
      lookaheadMs,
      inspect: 'composite',
    };
    window.__time = 0;
    window.__live = await openReplay(
      host,
      manifest,
      '/replay/',
      window.__input,
      window.__owner,
      () => {
        throw Error('Missing replay asset');
      },
    );
    const gl = document.querySelector('canvas').getContext('webgl2');
    const info = gl?.getExtension('WEBGL_debug_renderer_info');
    return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : null;
  }, { manifest, lookaheadMs });

  await page.waitForFunction(() => window.__live.settled);

  const timings = {};
  for (const mode of modes) timings[mode] = [];
  let maxCachedPhotos = 0;
  let maxCachedBytes = 0;

  // First verify strict past mode across every query in ascending time order with route enforcement!
  for (const q of queries) {
    strictCap = q.past_max_index;
    for (const rise of rises) {
      await page.evaluate(
        ({ f, rise }) => {
          const { camera, controls } = window.__live;
          camera.position.fromArray(f.position);
          camera.position.y += rise;
          camera.up.fromArray(f.up);
          camera.lookAt(controls.target.fromArray(f.forward).add(camera.position));
          const near = camera.near;
          camera.projectionMatrix.makePerspective(
            (-near * f.cx) / f.fx,
            (near * (1 - f.cx)) / f.fx,
            (near * f.cy) / f.fy,
            (-near * (1 - f.cy)) / f.fy,
            near,
            camera.far,
          );
          camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
          window.__input.mode = 'past';
          window.__input.inspect = 'composite';
          window.__time = f.t;
          controls.dispatchEvent({ type: 'change' });
        },
        { f: q.request, rise },
      );
      await page.waitForFunction(() => window.__live.settled);
      const { png, stats } = await page.evaluate(() => ({
        png: document.querySelector('canvas').toDataURL().split(',')[1],
        stats: { ...window.__live.stats },
      }));
      await writeFile(join(folder, `${q.index}-past-${rise}.png`), Buffer.from(png, 'base64'));
      timings.past.push(stats.lastDrawMs);
      maxCachedPhotos = Math.max(maxCachedPhotos, stats.cachedPhotos);
      maxCachedBytes = Math.max(maxCachedBytes, stats.cachedBytes);
    }
  }
  strictCap = null;

  // Render remaining modes (buffered, buffered-fill, buffered-guarded, offline) at identical poses.
  const otherModes = modes.filter((m) => m !== 'past');
  for (const mode of otherModes) {
    for (const q of queries) {
      for (const rise of rises) {
        await page.evaluate(
          ({ f, rise, mode }) => {
            const { camera, controls } = window.__live;
            camera.position.fromArray(f.position);
            camera.position.y += rise;
            camera.up.fromArray(f.up);
            camera.lookAt(controls.target.fromArray(f.forward).add(camera.position));
            const near = camera.near;
            camera.projectionMatrix.makePerspective(
              (-near * f.cx) / f.fx,
              (near * (1 - f.cx)) / f.fx,
              (near * f.cy) / f.fy,
              (-near * (1 - f.cy)) / f.fy,
              near,
              camera.far,
            );
            camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
            window.__input.mode = mode;
            window.__input.inspect = 'composite';
            window.__time = f.t;
            controls.dispatchEvent({ type: 'change' });
          },
          { f: q.request, rise, mode },
        );
        await page.waitForFunction(() => window.__live.settled);
        const { png, stats } = await page.evaluate(() => ({
          png: document.querySelector('canvas').toDataURL().split(',')[1],
          stats: { ...window.__live.stats },
        }));
        await writeFile(join(folder, `${q.index}-${mode}-${rise}.png`), Buffer.from(png, 'base64'));
        timings[mode].push(stats.lastDrawMs);
        maxCachedPhotos = Math.max(maxCachedPhotos, stats.cachedPhotos);
        maxCachedBytes = Math.max(maxCachedBytes, stats.cachedBytes);

        // Also capture the independent 'filled' inspection layer on rise=0 for buffered-fill to verify layer isolation.
        if (mode === 'buffered-fill' && rise === 0) {
          await page.evaluate(() => {
            window.__input.inspect = 'filled';
            window.__live.invalidate();
          });
          await page.waitForFunction(() => window.__live.settled);
          const fillOnlyPng = await page.evaluate(() => document.querySelector('canvas').toDataURL().split(',')[1]);
          await writeFile(join(folder, `${q.index}-inspect-filled-0.png`), Buffer.from(fillOnlyPng, 'base64'));
        }
      }
    }
  }

  await page.evaluate(() => {
    const gl = document.querySelector('canvas')?.getContext('webgl2');
    window.__owner.dispose();
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
  });

  if (errors.length) throw Error('Browser errors:\n' + errors.join('\n'));
  if (leakViolations.length) throw Error('Past-mode future leak violations: ' + JSON.stringify(leakViolations));

  await writeFile(
    join(folder, 'render_meta.json'),
    JSON.stringify(
      {
        browser: browser.version(),
        gpu,
        max_cached_photos: maxCachedPhotos,
        max_cached_bytes: maxCachedBytes,
        past_future_fetch_violations: leakViolations.length,
        draw_ms: timings,
      },
      null,
      2,
    ) + '\n',
  );
} finally {
  await browser?.close();
  await server.close();
}
