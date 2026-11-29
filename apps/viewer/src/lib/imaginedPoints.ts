/**
 * ``points.bin`` of an Imagined layer (docs/imagined.md): what a model painted where the video saw
 * nothing, one record per voxel of the mesh. A record is 16 bytes, little-endian: x, y, z as float32
 * in the mesh's own frame (the frame of ``scene.glb``), then r, g, b as uint8 (sRGB, as painted), then
 * one pad byte that keeps the next record's floats aligned.
 */

export const RECORD_BYTES = 16;

/** The bytes of a record before its colour: three float32. */
const COLOUR_AT = 12;

export interface ImaginedCloud {
  count: number;
  /** x, y, z of each point, ``3 * count`` numbers. */
  positions: Float32Array;
  /** r, g, b of each point, ``3 * count`` numbers. */
  colours: Uint8Array;
}

/**
 * The ``count`` points a file holds. A file that is not exactly ``count`` records long is refused: a
 * short one was cut off (it is not drawn half), and a long one is not the file ``count`` was
 * counted from.
 */
export function parseImaginedPoints(file: ArrayBuffer, count: number): ImaginedCloud {
  if (!Number.isInteger(count) || count < 0) throw new Error(`The imagined layer's point count is ${count}`);
  if (file.byteLength !== count * RECORD_BYTES) {
    throw new Error(`The imagined layer's points are ${file.byteLength} bytes; ${count} points take ${count * RECORD_BYTES}`);
  }
  const view = new DataView(file);
  const positions = new Float32Array(3 * count);
  const colours = new Uint8Array(3 * count);
  for (let k = 0; k < count; k++) {
    const at = k * RECORD_BYTES;
    for (let axis = 0; axis < 3; axis++) {
      positions[3 * k + axis] = view.getFloat32(at + 4 * axis, true);
      colours[3 * k + axis] = view.getUint8(at + COLOUR_AT + axis);
    }
  }
  return { count, positions, colours };
}
