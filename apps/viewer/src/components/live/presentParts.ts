import { Group } from 'three';
import type { SplatMesh } from '@sparkjsdev/spark';
import type { TrackFrame } from '@daycube/api-client';
import type { PresentSplats } from '../../lib/presentSplats';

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
 * Spark's splats of ``frame``'s ``splats``: one ``PackedSplats`` and ``SplatMesh`` a run, so that an object's run moves as a whole by its mesh's
 * place. The meshes are opaque surfels; Spark sorts them among themselves in the overlay's pass.
 */
export function presentPart(spark: Spark, frame: TrackFrame, splats: PresentSplats): PresentPart {
  const group = new Group();
  group.position.set(...splats.origin);
  const runs = splats.runs.map((run) => {
    const packed = new spark.PackedSplats({ maxSplats: run.count });
    const array = packed.ensureSplats(run.count);
    for (let n = 0; n < run.count; n++) {
      const s = run.start + n;
      const [c, q] = [3 * s, 4 * s];
      spark.setPackedSplat(
        array, n,
        splats.centers[c], splats.centers[c + 1], splats.centers[c + 2],
        splats.scales[c], splats.scales[c + 1], splats.scales[c + 2],
        splats.quaternions[q], splats.quaternions[q + 1], splats.quaternions[q + 2], splats.quaternions[q + 3],
        1,
        splats.colours[c] / 255, splats.colours[c + 1] / 255, splats.colours[c + 2] / 255,
      );
    }
    packed.numSplats = run.count;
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
