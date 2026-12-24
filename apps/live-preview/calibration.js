// Optical-axis depths are encoded in centimetres; a tape or rangefinder measures along the ray.
export const defaultFov = 75;
export const maxReferences = 9;

export function referenceAt(cm, w, h, x, y, rangeM) {
  if (!Number.isFinite(rangeM) || rangeM <= 0 || rangeM > 100)
    throw Error("Enter a measured camera-to-point distance above 0 and up to 100 metres.");
  if (![x, y].every(Number.isInteger) || x < 2 || y < 2 || x >= w - 2 || y >= h - 2)
    throw Error("Select a point farther from the image edge.");
  const patch = [];
  for (let row = y - 2; row <= y + 2; row++)
    for (let col = x - 2; col <= x + 2; col++) {
      const z = cm[row * w + col];
      if (z > 0) patch.push(z);
    }
  patch.sort((a, b) => a - b);
  if (!cm[y * w + x] || patch.length < 20)
    throw Error("Depth is missing at this point. Select another surface.");
  const depth = patch[Math.floor(patch.length / 2)] / 100;
  const localSpread = (patch[Math.floor(patch.length * 0.9)] - patch[Math.floor(patch.length * 0.1)]) / 100;
  if (localSpread > 0.12 * depth || Math.abs(cm[y * w + x] / 100 - depth) > 0.12 * depth)
    throw Error("Depth changes across this point. Select the interior of a flat surface.");
  return { depth, rangeM, rayOffset: Math.hypot(2 * x + 1 - w, 2 * y + 1 - h) / w };
}

export function fitScale(references, hfov) {
  if (!Number.isFinite(hfov) || hfov < 15 || hfov > 150)
    throw Error("Horizontal field of view must be between 15 and 150 degrees.");
  if (!references.length) return 1;
  const tangent = Math.tan((hfov * Math.PI) / 360);
  const ratios = references
    .map(({ rangeM, depth, rayOffset }) => rangeM / (depth * Math.hypot(1, rayOffset * tangent)))
    .sort((a, b) => a - b);
  const mid = Math.floor(ratios.length / 2);
  return ratios.length % 2 ? ratios[mid] : (ratios[mid - 1] + ratios[mid]) / 2;
}
