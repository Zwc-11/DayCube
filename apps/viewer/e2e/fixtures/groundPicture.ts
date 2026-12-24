import { deflateSync, crc32 } from 'node:zlib';
import type { SceneMeshGroundTexture } from '@daycube/api-client';

// The ground's picture of a scan (``scene.mesh.ground.texture``, as ``services/ingest/ingest/splat/groundtex.py`` writes it), for the specs of ``components/live/GroundLayer.tsx``: a texture over
// the floor of ``track.ts``' world, 60 x 60 texels of 0.1 m, from x = -3 to 3 and z = -8 to -2, whose colour says where on it a pixel is (red grows along ``u``, blue along ``v``)
// and whose confidence mask is 255 for x < 1, falls in a ramp from x = 1 to x = 2 and is 0 from x = 2 on. Written as PNG files with node's own zlib, so that no picture is kept in the repository.

export const GROUND_TEXTURE = {
  colour: 'mesh/ground.jpg',
  alpha: 'mesh/ground_alpha.png',
  origin: [-3, 0, -8],
  u: [1, 0, 0],
  v: [0, 0, 1],
  texel_m: 0.1,
  width: 60,
  height: 60,
} as const satisfies SceneMeshGroundTexture;

/** The colour (sRGB) of the texture's texel at column ``c``, row ``r``: green is fixed, red grows 3 a column and blue 3 a row, so each channel says where the pixel is (40 to 217). */
export const textureColour = (c: number, r: number): [number, number, number] => [40 + 3 * c, 120, 40 + 3 * r];

/** The texture's colour where the world point (``x``, ``z``) is: the texel that holds it. */
export function groundColourAt(x: number, z: number): [number, number, number] {
  const { origin, texel_m: texel } = GROUND_TEXTURE;
  return textureColour(Math.floor((x - origin[0]) / texel), Math.floor((z - origin[2]) / texel));
}

/** The mask's confidence (0-255) of the texel at column ``c``: full for the first 40 columns (x < 1), a ramp down over the next 10 and none from column 50 (x >= 2). */
export const confidenceOfColumn = (c: number): number => (c < 40 ? 255 : c >= 50 ? 0 : Math.round((255 * (49 - c)) / 9));

/** The confidence (0-1) at the world's x. */
export const confidenceAt = (x: number): number => confidenceOfColumn(Math.floor((x - GROUND_TEXTURE.origin[0]) / GROUND_TEXTURE.texel_m)) / 255;

function chunk(type: string, data: Buffer): Buffer {
  const head = Buffer.alloc(8);
  head.writeUInt32BE(data.length, 0);
  head.write(type, 4, 'latin1');
  const tail = Buffer.alloc(4);
  tail.writeUInt32BE(crc32(Buffer.concat([head.subarray(4), data])) >>> 0, 0);
  return Buffer.concat([head, data, tail]);
}

/** A PNG of ``width`` x ``height`` pixels, 8 bits, ``channels`` 1 (grey) or 3 (rgb), from ``pixel(column, row)``. */
export function png(width: number, height: number, channels: 1 | 3, pixel: (c: number, r: number) => number[]): Buffer {
  const rows: Buffer[] = [];
  for (let r = 0; r < height; r++) {
    const row = Buffer.alloc(1 + width * channels); // filter type 0: none
    for (let c = 0; c < width; c++) Buffer.from(pixel(c, r)).copy(row, 1 + c * channels);
    rows.push(row);
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8;
  header[9] = channels === 1 ? 0 : 2;
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', header), chunk('IDAT', deflateSync(Buffer.concat(rows))), chunk('IEND', Buffer.alloc(0))]);
}

/** The colour picture and the confidence mask of ``GROUND_TEXTURE``. (The colour is served as the PNG it is whatever the path's extension says: the browser reads what a file is from its bytes.) */
export function groundPictures(): { colour: Buffer; alpha: Buffer } {
  const { width, height } = GROUND_TEXTURE;
  return {
    colour: png(width, height, 3, (c, r) => textureColour(c, r)),
    alpha: png(width, height, 1, (c) => [confidenceOfColumn(c)]),
  };
}
