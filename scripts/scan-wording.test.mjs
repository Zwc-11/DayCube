import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/scanWording.ts: a LiDAR scan's point preview is named LiDAR's; a plain video's
// scan (depth_by: 'model') has a depth model's estimate, which is never called a measurement.
const source = await readFile(new URL('../apps/viewer/src/lib/scanWording.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { imagineStatus, imaginedBadge, meshCaption, meshSummary, pointsCaption, pointsName, pointsTab, splatSummary, trackStatus } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

const splat = (more) => ({ status: 'lidar', lidar: 'splat/lidar.splat', cameras: 'splat/cameras.json', points: 3000, bounds: null, ...more });
const mesh = (more) => ({ status: 'made', file: 'mesh/scene.glb', triangles: 12345, vertices: 7000, voxel_m: 0.04, bounds: null,
  check: { points: 900, median_m: 0.012, p90_m: 0.03 }, ...more });

test('a LiDAR scan is worded as it always was, with or without the field', () => {
  for (const entry of [splat(), splat({ depth_by: undefined }), null, undefined]) {
    assert.equal(pointsName(entry), 'LiDAR points');
    assert.equal(pointsName(entry, true), 'LiDAR points');
    assert.equal(pointsTab(entry), 'LiDAR');
  }
  assert.equal(pointsCaption(splat()), 'LiDAR points, 3,000');
  assert.equal(splatSummary(splat()), '3,000 LiDAR points; not trained yet');
  assert.equal(splatSummary(splat({ status: 'training' })), 'LiDAR points now; training the splat on the GPU');
  assert.equal(splatSummary(splat({ status: 'failed', error: 'no GPU\nmore' })), 'LiDAR points; training failed (no GPU)');
  assert.equal(meshSummary(mesh()), '12,345 triangles, 1.2 cm from the LiDAR');
  assert.equal(meshSummary(mesh({ check: { points: 0, median_m: null, p90_m: null } })), '12,345 triangles');
});

test('a training that goes or fails over a splat trained before names the splat that is drawn, not the points', () => {
  const trained = { ...splat({ depth_by: 'model' }), trained: 'splat/scene.splat', splats: 1_160_877, training: { trainer: 'brush', steps: 30000, minutes: 31.6, psnr_db: 21.34, ssim: 0.7 } };
  assert.equal(splatSummary({ ...trained, status: 'failed', error: 'no GPU\nmore' }), '1,160,877 splats, trained in 32 min, 21.3 dB on frames it never saw; training it again failed (no GPU)');
  assert.equal(splatSummary({ ...trained, status: 'training' }), '1,160,877 splats, trained in 32 min, 21.3 dB on frames it never saw; training it again on the GPU');
  assert.equal(splatSummary({ ...trained, status: 'trained' }), '1,160,877 splats, trained in 32 min, 21.3 dB on frames it never saw');
  for (const status of ['failed', 'training']) assert.doesNotMatch(splatSummary({ ...trained, status, error: 'x' }), /points/);
});

test('a depth model\'s scan says depth-model points, and its tab Points', () => {
  const model = splat({ depth_by: 'model' });
  assert.equal(pointsName(model), 'depth-model points');
  assert.equal(pointsName(model, true), 'Depth-model points');
  assert.equal(pointsTab(model), 'Points');
  assert.equal(pointsCaption(model), 'Depth-model points, 3,000');
  assert.equal(splatSummary(model), '3,000 depth-model points; not trained yet');
  assert.equal(splatSummary({ ...model, status: 'training' }), 'Depth-model points now; training the splat on the GPU');
  assert.equal(splatSummary({ ...model, status: 'failed', error: 'no GPU\nmore' }), 'Depth-model points; training failed (no GPU)');
  assert.equal(meshSummary(mesh({ depth_by: 'model' })), '12,345 triangles, 1.2 cm from the depth-model points');
});

test('no wording of a depth model\'s scan calls it LiDAR, and a trained splat\'s is the same either way', () => {
  const model = splat({ depth_by: 'model' });
  const trained = { ...model, status: 'trained', splats: 2_000_000, training: { trainer: 'brush', steps: 30000, minutes: 31.6, psnr_db: 21.34, ssim: 0.7 } };
  for (const text of [pointsCaption(model), splatSummary(model), splatSummary({ ...model, status: 'training' }),
    splatSummary({ ...model, status: 'failed', error: 'x' }), meshSummary(mesh({ depth_by: 'model' })), pointsTab(model)]) {
    assert.doesNotMatch(text, /lidar/i);
  }
  assert.equal(splatSummary(trained), splatSummary({ ...trained, depth_by: undefined }));
  assert.equal(splatSummary(trained), '2,000,000 splats, trained in 32 min, 21.3 dB on frames it never saw');
});

test('a mesh coloured from frames says so, and one without is worded as it always was', () => {
  const frames = { index: 'mesh/frames/index.json', count: 87, size: [480, 852], bytes: 4_000_000 };
  assert.equal(meshSummary(mesh({ frames })), '12,345 triangles, 1.2 cm from the LiDAR, coloured from 87 frames');
  assert.equal(meshSummary(mesh({ frames, check: { points: 0, median_m: null, p90_m: null } })), '12,345 triangles, coloured from 87 frames');
  assert.equal(meshSummary(mesh({ frames: { ...frames, count: 1 } })), '12,345 triangles, 1.2 cm from the LiDAR, coloured from 1 frame');
  assert.equal(meshSummary(mesh({ frames: { ...frames, count: 1234 }, depth_by: 'model' })), '12,345 triangles, 1.2 cm from the depth-model points, coloured from 1,234 frames');
  assert.equal(meshCaption(mesh({ frames })), 'mesh, 12,345 triangles, coloured from 87 frames');
  assert.equal(meshCaption(mesh()), 'mesh, 12,345 triangles');
  assert.equal(meshSummary(mesh({ frames: undefined })), '12,345 triangles, 1.2 cm from the LiDAR');
});

test('the Imagined badge and the painting status are as short as they can be', () => {
  assert.equal(imaginedBadge(0.662), 'Imagined 66%');
  assert.equal(imaginedBadge(0.665), 'Imagined 67%');
  assert.equal(imaginedBadge(1), 'Imagined 100%');
  assert.equal(imaginedBadge(0), 'Imagined 0%');
  assert.equal(imagineStatus('Imagining what the video did not see 12 of 30'), 'Imagining… 12 of 30');
  assert.equal(imagineStatus('Imagining what the video did not see, step 3 of 30'), 'Imagining… 3 of 30');
  assert.equal(imagineStatus('Imagining what the video did not see'), 'Imagining…');
  assert.equal(imagineStatus('Queued'), 'Imagining…');
});

test('the track job says what it is at, in a few words, and a failure in its own words', () => {
  assert.equal(trackStatus({ status: 'running', message: 'Making it play with the video 4 of 10', pct: 41 }), 'Live replay · making it · 41%');
  assert.equal(trackStatus({ status: 'running', message: 'Making it play with the video 3 of 8', pct: 37.5 }), 'Live replay · making it · 38%');
  // A step that has no count leaves the percentage at 0: none is made up.
  assert.equal(trackStatus({ status: 'running', message: 'Making it play with the video', pct: 0 }), 'Live replay · making it');
  assert.equal(trackStatus({ status: 'running', message: 'Making it play with the video' }), 'Live replay · making it');
  assert.equal(trackStatus({ status: 'running', message: 'Making its photographs ready 28 of 236', pct: 12 }), 'Live replay · its photographs · 12%');
  assert.equal(trackStatus({ status: 'queued', message: 'Queued', pct: 0 }), 'Live replay · waiting');
  assert.equal(trackStatus({ status: 'queued', message: 'Waiting for the video that was dropped', pct: 0 }), 'Live replay · waiting');
  assert.equal(trackStatus({ status: 'failed', message: 'The depth models stopped', pct: 41 }), 'Live replay failed: The depth models stopped');
  // No job at all (an API that has restarted, or a scan made before tracks were queued): it is not made.
  assert.equal(trackStatus(null), 'Live replay not made');
  for (const status of ['queued', 'running', 'failed']) assert.doesNotMatch(trackStatus({ status, message: 'x', pct: 5 }), /\bAI\b|LiDAR/);
  assert.doesNotMatch(trackStatus(null), /\bAI\b|LiDAR/);
});
