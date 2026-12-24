import type { Eye } from './walk';

/**
 * What a walker cannot go through: the scan's mesh, where it stands up between the knee and the eye, seen from above as a grid of cells. The mesh has a vertex every 4 cm or so, so its vertices
 * say which cells it is in, and a walk asks one cell and not half a million triangles. Pure.
 */

/** A cell's side, metres. A wall of the mesh, with its 4 cm voxels, has a vertex in every cell that it goes through. */
const CELL_M = 0.1;
/** Half a walker's width, metres: near half the breadth of a person's shoulders. Chosen. */
export const BODY_M = 0.25;
/** What is lower than this over the ground is stepped over or up, metres: a kerb, a stair, the noise of a depth model's floor. Chosen. */
const STEP_M = 0.35;
/** A cell is solid where the mesh is at ``STANDS`` or more of its levels, each ``LEVEL_M`` high: a wall or a counter's front, not a table's edge or a speck. Chosen on ten scans. */
const LEVEL_M = 0.15;
const STANDS = 3;

export interface Solid {
  blocked: (x: number, z: number) => boolean;
  /** Cells that block, for the tests. */
  cells: number;
}

/** The solid of a mesh whose vertices are in ``positions`` (x, y, z after another). Where the phone went along ``path`` nothing blocks: it is free, whatever the depth says. */
export function solidOf(positions: readonly ArrayLike<number>[], eye: Eye, path: readonly (readonly number[])[]): Solid {
  const key = (x: number, z: number): number => (Math.floor(x / CELL_M) + 32768) * 65536 + Math.floor(z / CELL_M) + 32768;
  // The eye's height is the same over a square metre, and there are many vertices in one.
  const eyes = new Map<string, number>();
  const eyeAt = (x: number, z: number): number => {
    const square = `${Math.floor(x)}|${Math.floor(z)}`;
    let y = eyes.get(square);
    if (y === undefined) eyes.set(square, (y = eye.at(Math.floor(x) + 0.5, Math.floor(z) + 0.5)));
    return y;
  };
  const levels = new Map<number, number>(); // a bit for each level that the mesh is at in a cell
  for (const list of positions) {
    for (let k = 0; k < list.length; k += 3) {
      const [x, y, z] = [list[k], list[k + 1], list[k + 2]];
      const top = eyeAt(x, z);
      const over = y - (top - eye.up + STEP_M);
      if (over < 0 || y > top) continue;
      const cell = key(x, z);
      levels.set(cell, (levels.get(cell) ?? 0) | (1 << Math.min(30, Math.floor(over / LEVEL_M))));
    }
  }
  const count = (bits: number): number => (bits ? (bits & 1) + count(bits >>> 1) : 0);
  const walls = new Set<number>();
  const around = (x: number, z: number, each: (cell: number) => void): void => {
    const reach = Math.ceil(BODY_M / CELL_M);
    for (let i = -reach; i <= reach; i++) for (let j = -reach; j <= reach; j++) if (Math.hypot(i, j) * CELL_M <= BODY_M) each(key(x + i * CELL_M, z + j * CELL_M));
  };
  // A walker is a point among walls that are thicker by half their width.
  for (const [cell, bits] of levels) if (count(bits) >= STANDS) around((Math.floor(cell / 65536) - 32768 + 0.5) * CELL_M, ((cell % 65536) - 32768 + 0.5) * CELL_M, (near) => walls.add(near));
  path.forEach((p, k) => {
    const next = path[k + 1] ?? p;
    const parts = Math.max(1, Math.ceil(Math.hypot(next[0] - p[0], next[2] - p[2]) / CELL_M));
    for (let i = 0; i < parts; i++) around(p[0] + ((next[0] - p[0]) * i) / parts, p[2] + ((next[2] - p[2]) * i) / parts, (near) => walls.delete(near));
  });
  return { blocked: (x, z) => walls.has(key(x, z)), cells: walls.size };
}
