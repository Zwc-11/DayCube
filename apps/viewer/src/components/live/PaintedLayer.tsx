import React, { useEffect, useRef } from 'react';
import { BufferAttribute, BufferGeometry, Mesh, type PerspectiveCamera, PlaneGeometry, Scene, ShaderMaterial, Vector2, type WebGLRenderTarget } from 'three';
import { FILLS } from '../../lib/fillers';
import type { PaintedProp } from '../../lib/usePainted';
import { FillChoice } from './fillChoice';
import { drawPhotos, photoSlot, photoTarget, placePhoto } from './photoMeshes';
import { ReplayPhotos } from './replayPhotos';
import type { TrackHost } from './TrackLayer';

/**
 * What a model painted of a scan's place (docs/scan-replay.md, "Painted pages"), for somebody who walks in it: the painted views that suit the camera best, chosen and drawn as the photographs that
 * fill the replay are (``ReplayLayer.tsx``), and behind everything that was filmed. It is one triangle in the memory layer's scene, over the backdrop, with no depth read or written: the mesh or the
 * splats are drawn over it, and the photographs over those. So a real pixel is there wherever there is one.
 *
 * More views may come while the person walks. The list grows, what is loaded stays, and the card is given one picture a frame.
 */

/** After the backdrop (-1), before everything of the scan (0). */
const RENDER_ORDER = -0.5;

const COVER = 'varying vec2 vUv; void main() { vUv = 0.5 * position.xy + 0.5; gl_Position = vec4( position.xy, 1.0, 1.0 ); }';
const SHOW = /* glsl */ `
uniform sampler2D uPainted;
varying vec2 vUv;
void main() {
	vec4 painted = texture2D( uPainted, vUv );
	if ( painted.a < 0.25 ) discard;
	gl_FragColor = vec4( painted.rgb, 1.0 ); // sRGB, as the canvas is
}`;

/** What the end-to-end tests read (``window.__painted``, development and test builds): the views there are, those drawn, and the longest that taking new ones held the page's thread, ms. */
export interface PaintedStatus {
  views: number;
  drawn: number;
  heldMs: number;
}
const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';

class PaintedDrawing {
  private readonly scene = new Scene();
  private readonly size = new Vector2();
  private readonly target: WebGLRenderTarget = photoTarget();
  private readonly sheet: PlaneGeometry;
  private readonly slots: ReturnType<typeof photoSlot>[];
  private readonly quad: Mesh<BufferGeometry, ShaderMaterial>;
  private readonly photos: ReplayPhotos;
  private readonly choice: FillChoice;
  private painted: PaintedProp;
  private shown = '';
  private heldMs = 0;

  constructor(private readonly host: TrackHost, memory: Scene, painted: PaintedProp) {
    this.painted = painted;
    const { width, height } = painted.pages;
    this.sheet = new PlaneGeometry(1, 1, width - 1, height - 1);
    this.photos = new ReplayPhotos(painted.base, painted.frames, painted.pages, painted.file, 2 * FILLS, () => {
      this.shown = '';
    });
    this.choice = new FillChoice(painted.frames, this.photos);
    this.slots = Array.from({ length: FILLS }, () => {
      const slot = photoSlot(this.sheet, new Vector2(width, height), this.size, { FILL: 1 }, FILLS);
      this.scene.add(slot);
      return slot;
    });
    const cover = new BufferGeometry().setAttribute('position', new BufferAttribute(Float32Array.of(-1, -1, 0, 3, -1, 0, -1, 3, 0), 3));
    this.quad = new Mesh(cover, new ShaderMaterial({ vertexShader: COVER, fragmentShader: SHOW, depthTest: false, depthWrite: false, uniforms: { uPainted: { value: this.target.texture } } }));
    this.quad.name = 'painted';
    this.quad.frustumCulled = false;
    this.quad.renderOrder = RENDER_ORDER;
    this.quad.onBeforeRender = (renderer, _scene, camera) => {
      const from = performance.now();
      this.choice.send(renderer);
      this.heldMs = Math.max(this.heldMs, performance.now() - from);
      drawPhotos(renderer, camera, this.scene, this.size, [this.target], () => undefined);
    };
    memory.add(this.quad);
  }

  /** The views there are from now on; false where they are not of the same grid, and need a drawing of their own. */
  take(painted: PaintedProp): boolean {
    const [a, b] = [this.painted, painted];
    if (a === b) return true;
    if (a.base !== b.base || a.pages.width !== b.pages.width || a.pages.height !== b.pages.height) return false;
    const from = performance.now();
    this.painted = painted;
    this.photos.list(painted.frames, painted.pages);
    this.choice.list(painted.frames);
    this.heldMs = Math.max(this.heldMs, performance.now() - from);
    return true;
  }

  /** Sets up what the view's camera sees of them; how many are drawn. */
  update(): number {
    const { camera } = this.host;
    const { frames } = this.painted;
    const picks = camera ? this.choice.at(camera as PerspectiveCamera, null) : [];
    this.photos.request(this.choice.wanted());
    let drawn = 0;
    this.slots.forEach((slot, rank) => {
      const photo = picks[rank] === undefined ? undefined : this.photos.get(frames[picks[rank]].key);
      slot.visible = !!photo;
      if (!photo) return;
      placePhoto(slot, frames[picks[rank]], photo, rank, true);
      drawn++;
    });
    const now = picks.join();
    if (now !== this.shown || !this.choice.settled) {
      this.shown = now;
      this.host.touch();
    }
    if (publishes) (window as unknown as { __painted?: PaintedStatus }).__painted = { views: frames.length, drawn, heldMs: this.heldMs };
    return drawn;
  }

  dispose(): void {
    this.quad.removeFromParent();
    this.quad.geometry.dispose();
    this.quad.material.dispose();
    this.photos.dispose();
    this.target.depthTexture?.dispose();
    this.target.dispose();
    for (const slot of this.slots) slot.material.dispose();
    this.sheet.dispose();
    this.host.touch();
    if (publishes) (window as unknown as { __painted?: PaintedStatus | null }).__painted = null;
  }
}

interface PaintedLayerProps {
  host: TrackHost | null;
  painted: PaintedProp;
  /** Told when some of it comes to be drawn and when none is any more. */
  onShown: (shown: boolean) => void;
}

export const PaintedLayer: React.FC<PaintedLayerProps> = ({ host, painted, onShown }) => {
  const now = useRef({ painted, onShown });
  now.current = { painted, onShown };
  useEffect(() => {
    const memory = host?.memory;
    if (!host || !memory) return;
    let made = new PaintedDrawing(host, memory, now.current.painted);
    let [frame, shown] = [0, false];
    const tick = (): void => {
      frame = requestAnimationFrame(tick);
      if (document.visibilityState !== 'visible') return;
      if (!made.take(now.current.painted)) {
        made.dispose();
        made = new PaintedDrawing(host, memory, now.current.painted);
      }
      if (shown !== made.update() > 0) now.current.onShown((shown = !shown));
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(frame);
      made.dispose();
      if (shown) now.current.onShown(false);
    };
  }, [host]);
  return null;
};
