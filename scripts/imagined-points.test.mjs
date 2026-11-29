import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';

// apps/viewer/src/lib/imaginedPoints.ts: the points.bin of an Imagined layer, 16 little-endian bytes a point.
const source = await readFile(new URL('../apps/viewer/src/lib/imaginedPoints.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022 } }).outputText;
const { RECORD_BYTES, parseImaginedPoints } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

/** A file of ``points`` (x, y, z, r, g, b), each record's pad byte ``pad``. */
function file(points, pad = 0) {
  const bytes = new ArrayBuffer(RECORD_BYTES * points.length);
  const view = new DataView(bytes);
  points.forEach(([x, y, z, r, g, b], k) => {
    [x, y, z].forEach((v, axis) => view.setFloat32(RECORD_BYTES * k + 4 * axis, v, true));
    [r, g, b, pad].forEach((v, i) => view.setUint8(RECORD_BYTES * k + 12 + i, v));
  });
  return bytes;
}

test('a record is 16 bytes', () => {
  assert.equal(RECORD_BYTES, 16);
});

test('the points are the file\'s records: three float32 in order, then three colour bytes', () => {
  const points = [[1.5, -2.25, 0.125, 255, 0, 17], [-0.04, 1000, -1000, 1, 2, 3], [0, 0, 0, 0, 0, 0]];
  const cloud = parseImaginedPoints(file(points), 3);
  assert.equal(cloud.count, 3);
  assert.deepEqual([...cloud.positions], points.flatMap((p) => p.slice(0, 3)).map(Math.fround));
  assert.deepEqual([...cloud.colours], points.flatMap((p) => p.slice(3)));
});

test('the floats are little-endian', () => {
  const bytes = new Uint8Array(16);
  bytes.set([0x00, 0x00, 0x80, 0x3f], 0); // 1.0
  bytes.set([0x00, 0x00, 0x00, 0xc0], 4); // -2.0
  bytes.set([0x00, 0x00, 0x00, 0x3f], 8); // 0.5
  const { positions } = parseImaginedPoints(bytes.buffer, 1);
  assert.deepEqual([...positions], [1, -2, 0.5]);
});

test('the pad byte is neither a colour nor a place', () => {
  const points = [[1, 2, 3, 10, 20, 30], [4, 5, 6, 40, 50, 60]];
  for (const pad of [0, 1, 0xab, 0xff]) {
    const cloud = parseImaginedPoints(file(points, pad), 2);
    assert.deepEqual([...cloud.colours], [10, 20, 30, 40, 50, 60]);
    assert.deepEqual([...cloud.positions], [1, 2, 3, 4, 5, 6]);
    assert.equal(cloud.colours.length, 6);
  }
});

test('a layer of no points is a file of no bytes', () => {
  const cloud = parseImaginedPoints(new ArrayBuffer(0), 0);
  assert.equal(cloud.count, 0);
  assert.equal(cloud.positions.length, 0);
  assert.equal(cloud.colours.length, 0);
});

test('a file that is not exactly count records long is refused', () => {
  const two = file([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]);
  assert.throws(() => parseImaginedPoints(two, 3), /32 bytes; 3 points take 48/); // a record short
  assert.throws(() => parseImaginedPoints(two.slice(0, 31), 2), /31 bytes/); // cut in the last pad byte
  assert.throws(() => parseImaginedPoints(two.slice(0, 20), 2), /20 bytes/); // cut in the middle of a record
  assert.throws(() => parseImaginedPoints(new ArrayBuffer(0), 1), /0 bytes/); // nothing came
  assert.throws(() => parseImaginedPoints(two, 1), /32 bytes; 1 points take 16/); // not the file the count was made from
  assert.equal(parseImaginedPoints(two, 2).count, 2);
});

test('a count that is not a whole number of points is refused', () => {
  for (const count of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.throws(() => parseImaginedPoints(new ArrayBuffer(16), count), /point count/);
  }
});
