/** Synthetic large-note typing, isolated from HTTP, indexing and inference. */
import { chromium } from '@playwright/test';
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const option = (name, fallback) => process.argv.includes(name) ? process.argv[process.argv.indexOf(name) + 1] : fallback;
const output = option('--output');
if (!output) throw new Error('--output is required');
const rows = Number(option('--rows', 1800));
const repeats = Number(option('--repeats', 31));
const port = 13119;
const markdown = '# Synthetic note\n\n<!-- daycube:start -->\n## On screen\n\n' +
  Array.from({ length: rows }, (_, i) => `- 09:00 **Synthetic ${i}**: [[Notes/Topic ${i % 20}|Topic]] and ` +
    '`evidence` read from a synthetic page. ' + 'A realistic paragraph with words and numbers 123. '.repeat(4)).join('\n') +
  '\n<!-- daycube:end -->\n';
const note = { path: 'Load fixture.md', title: 'Load fixture', identity: null, kind: 'note', markdown,
  links: [], backlinks: [], file: '/synthetic/Load fixture.md', modified: '2026-11-16T10:00:00-05:00' };
const server = spawn(process.execPath, [path.resolve('node_modules/vite/bin/vite.js'), '--host', '127.0.0.1', '--port', `${port}`, '--strictPort'],
  { cwd: 'apps/viewer', stdio: 'ignore', windowsHide: true });
let browser;
try {
  const url = `http://127.0.0.1:${port}/e2e/fixtures/note-profile.html`;
  for (let i = 0; i < 150; i++) {
    try { if ((await fetch(url)).ok) break; } catch {}
    if (server.exitCode !== null || i === 149) throw new Error('Vite did not start');
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  await page.route('**/api/**', (route) => route.fulfill({ json: note }));
  await page.goto(url);
  await page.getByTestId('note').waitFor();
  await page.waitForTimeout(300);
  const input = page.getByRole('textbox', { name: 'Benchmark search' });
  const wall = [], commits = [];
  for (let i = 0; i < repeats + 5; i++) {
    await page.evaluate(() => { window.noteProfile.times.length = 0; });
    const start = performance.now();
    await input.fill(`query${i}`);
    await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const duration = performance.now() - start;
    const time = await page.evaluate(() => window.noteProfile.times.reduce((a, b) => a + b, 0));
    if (i >= 5) { wall.push(duration); commits.push(time); }
  }
  const dom = await page.getByTestId('note').innerHTML();
  const hash = (data) => createHash('sha256').update(data).digest('hex');
  const stats = (values) => { const sorted = [...values].sort((a,b) => a-b); return { median_ms: sorted[Math.floor(sorted.length/2)], p95_ms: sorted[Math.floor(sorted.length*.95)], samples_ms: values }; };
  const sources = ['apps/viewer/src/components/knowledge/NotePanel.tsx', 'apps/viewer/src/lib/markdown.tsx',
    'apps/viewer/e2e/fixtures/note-profile.tsx', 'eval/benchmark_note_render.mjs', 'package-lock.json'];
  const report = { revision: execFileSync('git', ['rev-parse', 'HEAD'], {encoding: 'utf8'}).trim(),
    environment: { cpu: os.cpus()[0].model, node: process.version, browser: browser.version(), platform: os.platform() },
    workload: { rows, markdown_bytes: Buffer.byteLength(markdown), repeats, warmups: 5, viewport: [1600,1000] },
    operations: { parent_typing_react: stats(commits), parent_typing_wall: stats(wall) }, output_sha256: hash(dom),
    source_hashes: Object.fromEntries(await Promise.all(sources.map(async (s) => [s, hash(await readFile(s))]))),
    limits: 'Development React Profiler, synthetic note. Parent typing update excludes initial mounting and HTTP. Wall samples include Playwright and two animation frames. DOM output equality is checked; this is not a native WebView2 latency guarantee.' };
  if (option('--compare')) {
    const before = JSON.parse(await readFile(option('--compare'), 'utf8'));
    if (JSON.stringify(before.workload) !== JSON.stringify(report.workload) || before.output_sha256 !== report.output_sha256) throw new Error('Workload or rendered note differs');
  }
  await mkdir(path.dirname(output), {recursive: true});
  await writeFile(output, JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify({ workload: report.workload, operations: report.operations, output_sha256: report.output_sha256 }));
} finally { await browser?.close(); server.kill(); }
