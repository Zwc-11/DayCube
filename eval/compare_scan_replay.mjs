// Offline visual comparison. The two existing renderers get the same pose,
// vertical FOV, aspect and time. Neither side is an independent reference.
// node eval/compare_scan_replay.mjs <moment folder> <output folder> [seconds] [fixed rise in metres]
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { join } from 'node:path';
import { createServer } from 'vite';
import { chromium } from 'playwright';
import { validateContract } from '../packages/schemas/src/runtime.mjs';

const [moment, out, duration, rise] = process.argv.slice(2);
const replay = validateContract('scan_replay', JSON.parse(await readFile(join(moment, 'replay/index.json'))));
if (rise !== undefined) {
  if (!Number.isFinite(Number(rise)) || Number(rise) < 0 || Number(rise) > 0.85) throw Error('Expected 0–0.85 m');
  for (const frame of replay.frames) frame.lift_m = Number(rise);
}
const folder = join(moment, 'replay', replay.revision);
const seconds = Math.min(Number(duration || 24), replay.frames.at(-1).t);
if (!Number.isFinite(seconds) || seconds <= 0 || seconds > 120) throw Error('Expected a duration up to 120 s');
const fps = 24;
await mkdir(out, {recursive: true});
const server = await createServer({ root: 'apps/viewer', server: { host: '127.0.0.1', port: 0, strictPort: false } });
let browser, encoder;
try {
  await server.listen();
  browser = await chromium.launch({ channel: 'chromium', args: ['--force_high_performance_gpu', '--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width: 1320, height: 740 } });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  await page.route('**/synthetic/scene.splat', r => r.fulfill({ path: join(moment, 'splat/scene.splat') }));
  await page.route(/\/pack\/(\d{5}\.jpg|grid\.png)$/, r =>
    r.fulfill({ path: join(folder, r.request().url().split('/').pop()) }));
  await page.goto(server.resolvedUrls.local[0] + 'e2e/fixtures/scene-lifecycle.html');
  await page.evaluate(() => {
    document.querySelector('#root > div').style.cssText = 'display:flex;width:640px;height:600px';
    window.sceneProfile.show('splat');
  });
  await page.waitForSelector('[data-testid="splat-view"][data-state="ready"]', {timeout: 90000});
  await page.evaluate(async ({ data, rise }) => {
    const { openReplay } = await import('/src/lib/replay.ts');
    const { SceneResources } = await import('/src/lib/sceneResources.ts');
    const original = document.querySelector('[data-testid="splat-view"]');
    const host = document.body.appendChild(document.createElement('div'));
    host.style.cssText = 'position:absolute;left:650px;top:0;width:640px;height:600px';
    window.time = 0;
    window.owner = new SceneResources();
    let failure = false;
    window.current = await openReplay(host, data, '/pack/',
      { clock: () => window.time, following: true, elevated: true }, window.owner,
      () => { failure = true; });
    const result = document.createElement('canvas');
    result.width = 1288; result.height = 688;
    const ctx = result.getContext('2d');
    const next = () => new Promise(requestAnimationFrame);
    window.capture = async t => {
      const deadline = performance.now() + 30000;
      const wait = async () => {
        if (failure || performance.now() > deadline) throw Error('Failed to render a comparison frame');
        await next();
      };
      window.time = t;
      while (!window.current.settled) await wait();
      const { camera } = window.current;
      const old = window.__splat;
      old.camera.copy(camera);
      old.touch(600);
      const previous = old.frames;
      while (old.frames - previous < 5) await wait();
      if (!camera.matrixWorld.equals(old.camera.matrixWorld) ||
          !camera.projectionMatrix.equals(old.camera.projectionMatrix)) throw Error('Camera mismatch');
      const left = original.querySelector('canvas'), right = host.querySelector('canvas');
      if (left.width !== right.width || left.height !== right.height) throw Error('Resolution mismatch');
      ctx.fillStyle = '#111419'; ctx.fillRect(0,0,result.width,result.height);
      ctx.fillStyle = '#f1f3f6'; ctx.font = '600 22px Segoe UI, sans-serif';
      ctx.fillText('Trained splat', 20, 34);
      ctx.fillText('3D replay', 668, 34);
      ctx.fillStyle = '#b5c0cd'; ctx.font = '17px Segoe UI, sans-serif';
      ctx.fillText('Static reconstruction  /  same camera' + (rise == null ? '' : '  /  fixed rise +' + rise + ' m'), 20, 62);
      ctx.fillText('Recorded frames  /  estimated geometry', 668, 62);
      ctx.font = '18px Consolas, monospace';
      ctx.fillText(t.toFixed(2) + ' s', 1180, 34);
      ctx.drawImage(left, 0, 84); ctx.drawImage(right, 648, 84);
      return result.toDataURL('image/jpeg', 0.95).split(',')[1];
    };
  }, { data: replay, rise });
  await page.waitForTimeout(2200);
  console.log('Drawing', await page.evaluate(() => window.__splat.gpu.name));
  encoder = spawn('ffmpeg', ['-nostdin', '-v', 'error', '-y', '-framerate', String(fps), '-f', 'image2pipe',
    '-c:v', 'mjpeg', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '16',
    '-movflags', '+faststart', join(out, 'comparison.mp4')], {windowsHide:true,stdio:['pipe','ignore','inherit']});
  const exited = once(encoder, 'exit');
  for (let i = 0; i < Math.ceil(fps * seconds); i++) {
    const data = Buffer.from(await page.evaluate(t => window.capture(t), i/fps), 'base64');
    if (errors.length) throw Error(errors.join('\n'));
    if (!encoder.stdin.write(data)) await once(encoder.stdin, 'drain');
    if (i % fps === 0) {
      await writeFile(join(out, 'compare-' + i/fps + '.jpg'), data);
      console.log('Captured', i/fps, 's');
    }
  }
  encoder.stdin.end();
  if ((await exited)[0] !== 0) throw Error('Video encoding failed');
  await page.evaluate(() => { window.owner.dispose(); window.sceneProfile.hide(); });
} finally {
  encoder?.kill();
  await browser?.close();
  await server.close();
}
