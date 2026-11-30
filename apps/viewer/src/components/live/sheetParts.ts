import { BufferAttribute, BufferGeometry, DoubleSide, Matrix4, MeshBasicMaterial, type MeshBasicMaterialParameters, SRGBColorSpace, Texture } from 'three';
import type { Sheet } from '../../lib/liveSheet';

/** What a sheet is drawn with: its geometry, its picture as an unlit material seen from both sides, and its place. */
export interface SheetParts {
  geometry: BufferGeometry;
  material: MeshBasicMaterial;
  matrix: Matrix4;
}

/**
 * The three.js parts of ``sheet``, textured with its ``bitmap``. The live view (``LiveScene``) and a scan's track
 * (``TrackLayer``) draw sheets alike; ``material`` is what the second adds to the first's (a depth offset).
 */
export function sheetParts(sheet: Sheet, bitmap: ImageBitmap, material: MeshBasicMaterialParameters = {}): SheetParts {
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(sheet.positions, 3));
  geometry.setAttribute('uv', new BufferAttribute(sheet.uvs, 2));
  geometry.setIndex(new BufferAttribute(sheet.indices, 1));
  const map = new Texture(bitmap);
  map.flipY = false; // an ImageBitmap is not flipped on upload; the sheet's v counts down from the picture's top
  map.colorSpace = SRGBColorSpace;
  map.needsUpdate = true;
  return { geometry, material: new MeshBasicMaterial({ ...material, map, side: DoubleSide }), matrix: new Matrix4().fromArray(sheet.placement) };
}

/** Frees what ``sheetParts`` made on the GPU. The bitmap is its owner's. */
export function disposeSheetParts(parts: SheetParts): void {
  parts.geometry.dispose();
  parts.material.map?.dispose();
  parts.material.dispose();
}
