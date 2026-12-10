import { Group } from 'three';
import type { SplatMesh } from '@sparkjsdev/spark';
import type { TrackFrame } from '@daycube/api-client';
import type { PackedPresent } from '../../lib/presentPack';

export type Spark = typeof import('@sparkjsdev/spark');

/** One run of a frame's splats (``PresentRun``) as a Spark mesh: an object's pixels, which the layer moves by setting its place, or still ones. */
export interface PresentRunMesh {
  id: number;
  mover: boolean;
  count: number;
  mesh: SplatMesh;
}

/** A track frame built for the overlay's Spark pass: its runs under ``group``, which stands at the frame's camera. */
export interface PresentPart {
  key: string;
  t: number;
  group: Group;
  runs: PresentRunMesh[];
}

/** Whether a run is of a followed object, which moves with its velocity: an id of the object file (``PresentInputs.ids``), not 0 or 255. */
export const isObject = (id: number): boolean => id >= 1 && id <= 254;

/**
 * Spark's meshes of ``frame``'s splats, packed where they were built (``PackedPresent``): one ``PackedSplats`` and ``SplatMesh`` a run, so that
 * an object's run moves as a whole by its mesh's place. The arrays are Spark's own layout, taken as they are. The meshes are opaque surfels;
 * Spark sorts them among themselves in the overlay's pass.
 */
export function presentPart(spark: Spark, frame: TrackFrame, built: PackedPresent): PresentPart {
  const group = new Group();
  group.position.set(...built.origin);
  const runs = built.runs.map((run) => {
    const packed = new spark.PackedSplats({ packedArray: run.packed, numSplats: run.count });
    const mesh = new spark.SplatMesh({ packedSplats: packed, raycastable: false, editable: false });
    group.add(mesh);
    return { id: run.id, mover: run.mover, count: run.count, mesh };
  });
  return { key: frame.key, t: frame.t, group, runs };
}

/** Frees what ``presentPart`` made: the meshes' splats on the GPU. */
export function disposePresentPart(part: PresentPart): void {
  part.group.removeFromParent();
  for (const run of part.runs) run.mesh.dispose();
}
