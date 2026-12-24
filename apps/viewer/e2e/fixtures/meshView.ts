import type { Page } from '@playwright/test';

// What the specs that look at a mesh view share: a glTF binary to serve as the scan's mesh, a picture to serve as a frame of it, and the colour the view's canvas shows where a world spot is.

/** A glTF binary of triangles: positions (xyz), a linear colour (rgb) for each vertex, and the indices. ``generator``: what the file says wrote it. */
export function glb(positions: number[], colours: number[], indices: number[], generator?: string): Buffer {
  const bin = Buffer.concat([Buffer.from(new Float32Array(positions).buffer), Buffer.from(new Float32Array(colours).buffer), Buffer.from(new Uint16Array(indices).buffer)]);
  const [a, b] = [positions.length * 4, indices.length * 2];
  const axis = (k: number) => positions.filter((_, i) => i % 3 === k);
  const gltf = {
    asset: { version: '2.0', generator },
    scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, COLOR_0: 1 }, indices: 2 }] }],
    buffers: [{ byteLength: bin.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: a },
      { buffer: 0, byteOffset: a, byteLength: a },
      { buffer: 0, byteOffset: 2 * a, byteLength: b },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: positions.length / 3, type: 'VEC3', min: [0, 1, 2].map((k) => Math.min(...axis(k))), max: [0, 1, 2].map((k) => Math.max(...axis(k))) },
      { bufferView: 1, componentType: 5126, count: positions.length / 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5123, count: indices.length, type: 'SCALAR' },
    ],
  };
  let json = Buffer.from(JSON.stringify(gltf));
  json = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 0x20)]);
  const binPadded = Buffer.concat([bin, Buffer.alloc((4 - (bin.length % 4)) % 4)]);
  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0);
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(12 + 8 + json.length + 8 + binPadded.length, 8);
  const chunk = (data: Buffer, type: number) => {
    const head = Buffer.alloc(8);
    head.writeUInt32LE(data.length, 0);
    head.writeUInt32LE(type, 4);
    return Buffer.concat([head, data]);
  };
  return Buffer.concat([header, chunk(json, 0x4e4f534a), chunk(binPadded, 0x004e4942)]);
}

/** Horizontal quads (y, x range, z range, linear rgb) as a glTF binary. */
export function flatQuadsGlb(quads: { y: number; x: [number, number]; z: [number, number]; colour: [number, number, number] }[], generator?: string): Buffer {
  const positions: number[] = [];
  const colours: number[] = [];
  const indices: number[] = [];
  quads.forEach(({ y, x, z, colour }, k) => {
    positions.push(x[0], y, z[0], x[1], y, z[0], x[1], y, z[1], x[0], y, z[1]);
    for (let i = 0; i < 4; i++) colours.push(...colour);
    indices.push(...[0, 1, 2, 0, 2, 3].map((i) => 4 * k + i));
  });
  return glb(positions, colours, indices, generator);
}

/** The colour (rgb) the canvas inside ``view`` (a selector) shows where each world spot is drawn, seen by the camera of the mesh view mounted
 *  last (``holder`` ``__mesh``), or of the splat view (``__splat``). */
export function drawnAt(page: Page, view: string, spots: Record<string, readonly number[]>, holder: '__mesh' | '__splat' = '__mesh'): Promise<Record<string, number[]>> {
  return page.evaluate(({ spots, view, holder }) => {
    const { camera } = (window as any)[holder];
    camera.updateMatrixWorld();
    const canvas = document.querySelector(`${view} canvas`) as HTMLCanvasElement;
    const copy = document.createElement('canvas');
    copy.width = canvas.width;
    copy.height = canvas.height;
    const g = copy.getContext('2d')!;
    g.drawImage(canvas, 0, 0);
    const V = camera.matrixWorldInverse.elements;
    const P = camera.projectionMatrix.elements;
    const out: Record<string, number[]> = {};
    for (const [name, [x, y, z]] of Object.entries(spots)) {
      const vx = V[0] * x + V[4] * y + V[8] * z + V[12], vy = V[1] * x + V[5] * y + V[9] * z + V[13], vz = V[2] * x + V[6] * y + V[10] * z + V[14];
      const cx = P[0] * vx + P[4] * vy + P[8] * vz + P[12], cy = P[1] * vx + P[5] * vy + P[9] * vz + P[13];
      const px = Math.round((cx / -vz * 0.5 + 0.5) * copy.width), py = Math.round((0.5 - (cy / -vz) * 0.5) * copy.height);
      out[name] = Array.from(g.getImageData(px, py, 1, 1).data.slice(0, 3));
    }
    return out;
  }, { spots, view, holder });
}

/** The frames' colours as the canvas shows them, within JPEG's and the sRGB round trip's error. */
export const TOLERANCE = 24;
export const away = (a: number[], b: readonly number[]) => Math.max(...a.map((v, k) => Math.abs(v - b[k])));
/** A vertex colour is linear in the file and sRGB on screen. */
export const srgb = (linear: readonly number[]) => linear.map((l) => Math.round(255 * (l <= 0.0031308 ? 12.92 * l : 1.055 * l ** (1 / 2.4) - 0.055)));

/** A JPEG of two flat colours, as the video's frames would be: one above the other ('rows') or side by side ('columns'). */
export async function halvesJpeg(page: Page, halves: number[][], by: 'rows' | 'columns'): Promise<Buffer> {
  const base64 = await page.evaluate(({ halves, by }) => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const g = canvas.getContext('2d')!;
    halves.forEach((c, k) => {
      g.fillStyle = `rgb(${c.join(',')})`;
      if (by === 'rows') g.fillRect(0, 64 * k, 128, 64);
      else g.fillRect(64 * k, 0, 64, 128);
    });
    return canvas.toDataURL('image/jpeg', 0.95).split(',')[1];
  }, { halves, by });
  return Buffer.from(base64, 'base64');
}

/** An 8-bit grey PNG of ``w`` x ``h`` bytes (rows from the top): a frame's mover mask is one, 255 where it saw something that moved. */
export async function greyPng(w: number, h: number, grey: Uint8Array): Promise<Buffer> {
  const { deflateSync } = await import('node:zlib');
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (data: Buffer) => {
    let c = 0xffffffff;
    for (const byte of data) c = crcTable[(c ^ byte) & 255] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type), data]);
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const sum = Buffer.alloc(4);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([length, body, sum]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(w, 0);
  head.writeUInt32BE(h, 4);
  head.set([8, 0, 0, 0, 0], 8); // 8 bits, grey, no interlace
  const rows = Buffer.concat(Array.from({ length: h }, (_, y) => Buffer.concat([Buffer.from([0]), Buffer.from(grey.subarray(y * w, (y + 1) * w))])));
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', head), chunk('IDAT', deflateSync(rows)), chunk('IEND', Buffer.alloc(0))]);
}
