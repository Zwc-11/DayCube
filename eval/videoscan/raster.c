/* A picture of 3D Gaussians on the processor, by Brush 0.3.0's own rule (its shaders at the tag v0.3.0:
 * crates/brush-render/src/shaders/project_forward.wgsl, project_visible.wgsl, helpers.wgsl, rasterize.wgsl), so that a trained splat
 * scored here is scored as its trainer scores it. heldout.py compiles it and calls it through ctypes.
 *
 * Each splat's covariance is projected through the perspective's derivative at its centre (clamped to 15% outside the picture), 0.3
 * squared pixels are added to its axes, and it is drawn where its opacity is 1/255 or more; the splats are composed front to back by
 * their depth, over black, until 1/10,000 of the light is left. A pixel is drawn at its middle: its index + 0.5. */

#include <math.h>
#include <stdlib.h>

typedef struct {
  float z;
  long index;
} Order;

static int by_depth(const void *a, const void *b) {
  const Order *p = a, *q = b;
  if (p->z != q->z) return p->z < q->z ? -1 : 1;
  return p->index < q->index ? -1 : p->index > q->index;
}

static float clampf(float v, float low, float high) { return v < low ? low : v > high ? high : v; }

/* The colour of spherical harmonics `sh` (count x 3, coefficient by coefficient) of `degree` (0 to 3) seen along the unit `d`. */
static void shade(const float *sh, int degree, const float d[3], float rgb[3]) {
  const float x = d[0], y = d[1], z = d[2];
  float basis[16] = {0.2820947917738781f};
  int count = 1;
  if (degree >= 1) {
    basis[1] = -0.48860251190292f * y;
    basis[2] = 0.48860251190292f * z;
    basis[3] = -0.48860251190292f * x;
    count = 4;
  }
  if (degree >= 2) {
    basis[4] = 0.5462742152960395f * 2 * x * y;
    basis[5] = -1.092548430592079f * z * y;
    basis[6] = 0.9461746957575601f * z * z - 0.3153915652525201f;
    basis[7] = -1.092548430592079f * z * x;
    basis[8] = 0.5462742152960395f * (x * x - y * y);
    count = 9;
  }
  if (degree >= 3) {
    const float c1 = x * x - y * y, s1 = 2 * x * y, a = -2.285228997322329f * z * z + 0.4570457994644658f;
    basis[9] = -0.5900435899266435f * (x * s1 + y * c1);
    basis[10] = 1.445305721320277f * z * s1;
    basis[11] = a * y;
    basis[12] = z * (1.865881662950577f * z * z - 1.119528997770346f);
    basis[13] = a * x;
    basis[14] = 1.445305721320277f * z * c1;
    basis[15] = -0.5900435899266435f * (x * c1 - y * s1);
    count = 16;
  }
  for (int c = 0; c < 3; c++) {
    float sum = 0.5f;
    for (int k = 0; k < count; k++) sum += basis[k] * sh[3 * k + c];
    rgb[c] = sum > 0 ? sum : 0; /* the shader's max(color, 0) */
  }
}

/* Draw `n` splats (centre n x 3, linear scale n x 3, rotation n x 4 as w x y z, opacity n, harmonics n x count x 3) from the camera
 * `w2c` (3 x 4, row by row: x right, y down, z ahead) with fx, fy, cx, cy = `lens` (px, from the picture's corner) into `rgb`
 * (h x w x 3) and `alpha` (h x w), which the caller has zeroed. `weight` (n, or NULL) gets the most that each splat gives any one
 * pixel, its opacity there times the light that reaches it. Returns how many splats are in the picture, -1 without memory. */
long draw(long n, const float *centre, const float *scale, const float *rotation, const float *opacity, const float *sh, int degree,
          const float *w2c, const float *lens, int w, int h, float *rgb, float *alpha, float *weight) {
  const float fx = lens[0], fy = lens[1], cx = lens[2], cy = lens[3];
  const int coefficients = 3 * (degree + 1) * (degree + 1);
  float eye[3];
  for (int k = 0; k < 3; k++) eye[k] = -(w2c[k] * w2c[3] + w2c[4 + k] * w2c[7] + w2c[8 + k] * w2c[11]);
  Order *order = malloc((size_t)(n ? n : 1) * sizeof *order);
  float *left = malloc((size_t)w * h * sizeof *left); /* the light still to come through each pixel; below 0: none is */
  if (!order || !left) {
    free(order);
    free(left);
    return -1;
  }
  for (long p = 0; p < (long)w * h; p++) left[p] = 1;
  long drawn = 0;
  for (long i = 0; i < n; i++) {
    const float *m = centre + 3 * i;
    const float z = w2c[8] * m[0] + w2c[9] * m[1] + w2c[10] * m[2] + w2c[11];
    if (z >= 0.01f && z <= 1e10f && opacity[i] >= 1.0f / 255) order[drawn++] = (Order){z, i};
  }
  qsort(order, (size_t)drawn, sizeof *order, by_depth);
  long seen = 0;
  for (long o = 0; o < drawn; o++) {
    const long i = order[o].index;
    const float *m = centre + 3 * i, *s = scale + 3 * i, *q = rotation + 4 * i, z = order[o].z;
    const float norm = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!(norm >= 1e-6f)) continue;
    const float r = 1 / sqrtf(norm), a = q[0] * r, b = q[1] * r, c = q[2] * r, d = q[3] * r;
    const float R[9] = {1 - 2 * (c * c + d * d), 2 * (b * c - a * d),     2 * (b * d + a * c),
                        2 * (b * c + a * d),     1 - 2 * (b * b + d * d), 2 * (c * d - a * b),
                        2 * (b * d - a * c),     2 * (c * d + a * b),     1 - 2 * (b * b + c * c)};
    const float X = w2c[0] * m[0] + w2c[1] * m[1] + w2c[2] * m[2] + w2c[3];
    const float Y = w2c[4] * m[0] + w2c[5] * m[1] + w2c[6] * m[2] + w2c[7];
    const float u = clampf(X / z, (-0.15f * w - cx) / fx, (1.15f * w - cx) / fx);
    const float v = clampf(Y / z, (-0.15f * h - cy) / fy, (1.15f * h - cy) / fy);
    /* the two rows of J W R S, whose product with itself is the covariance on the picture */
    float row[2][3];
    for (int k = 0; k < 3; k++) {
      const float ax = (w2c[0] * R[k] + w2c[1] * R[3 + k] + w2c[2] * R[6 + k]) * s[k];
      const float ay = (w2c[4] * R[k] + w2c[5] * R[3 + k] + w2c[6] * R[6 + k]) * s[k];
      const float az = (w2c[8] * R[k] + w2c[9] * R[3 + k] + w2c[10] * R[6 + k]) * s[k];
      row[0][k] = fx / z * (ax - u * az);
      row[1][k] = fy / z * (ay - v * az);
    }
    const float xx = row[0][0] * row[0][0] + row[0][1] * row[0][1] + row[0][2] * row[0][2] + 0.3f;
    const float yy = row[1][0] * row[1][0] + row[1][1] * row[1][1] + row[1][2] * row[1][2] + 0.3f;
    const float xy = row[0][0] * row[1][0] + row[0][1] * row[1][1] + row[0][2] * row[1][2];
    const float det = xx * yy - xy * xy;
    if (!(det >= 1e-24f)) continue;
    const float power = logf(255 * opacity[i]), wide = sqrtf(2 * power * xx), high = sqrtf(2 * power * yy);
    const float px = fx * X / z + cx, py = fy * Y / z + cy;
    if (!(px + wide > 0 && px - wide < w && py + high > 0 && py - high < h)) continue;
    const int x0 = (int)clampf(floorf(px - wide), 0, w - 1), x1 = (int)clampf(ceilf(px + wide), 0, w - 1);
    const int y0 = (int)clampf(floorf(py - high), 0, h - 1), y1 = (int)clampf(ceilf(py + high), 0, h - 1);
    const float A = yy / det, B = -xy / det, C = xx / det;
    float to[3] = {m[0] - eye[0], m[1] - eye[1], m[2] - eye[2]}, colour[3];
    const float far = 1 / sqrtf(to[0] * to[0] + to[1] * to[1] + to[2] * to[2]);
    for (int k = 0; k < 3; k++) to[k] *= far;
    shade(sh + coefficients * i, degree, to, colour);
    seen++;
    for (int y = y0; y <= y1; y++) {
      const float dy = py - (y + 0.5f);
      for (int x = x0; x <= x1; x++) {
        const long p = (long)y * w + x;
        if (left[p] < 0) continue;
        const float dx = px - (x + 0.5f), sigma = 0.5f * (A * dx * dx + C * dy * dy) + B * dx * dy;
        if (!(sigma >= 0 && sigma <= power)) continue; /* its opacity here is under 1/255 */
        float here = opacity[i] * expf(-sigma);
        if (here > 0.999f) here = 0.999f;
        const float next = left[p] * (1 - here);
        if (next <= 1e-4f) { /* the shader stops here, before this splat */
          alpha[p] = 1 - left[p];
          left[p] = -1;
          continue;
        }
        const float gives = here * left[p];
        for (int k = 0; k < 3; k++) rgb[3 * p + k] += colour[k] * gives;
        if (weight && gives > weight[i]) weight[i] = gives;
        left[p] = next;
      }
    }
  }
  for (long p = 0; p < (long)w * h; p++)
    if (left[p] >= 0) alpha[p] = 1 - left[p];
  free(order);
  free(left);
  return seen;
}
