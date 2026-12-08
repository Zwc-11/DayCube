import React, { useEffect } from 'react';
import {
  BufferAttribute,
  BufferGeometry,
  DoubleSide,
  LinearFilter,
  LinearMipmapLinearFilter,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  NoColorSpace,
  SRGBColorSpace,
  type Texture,
  TextureLoader,
} from 'three';
import type { SceneMeshGroundTexture } from '@daycube/api-client';
import { GROUND_ANISOTROPY, GROUND_RENDER_ORDER, groundQuad, groundTextureProblem } from '../../lib/groundTexture';
import type { TrackHost } from './TrackLayer';

/**
 * The ground as the cameras' own pixels (``scene.mesh.ground.texture``, ``services/ingest/ingest/splat/groundtex.py``): one textured quad on the ground plane, drawn in the memory layer's
 * scene (so that the memory mesh or the splats stand in front of it where they are nearer) and with depth testing, in the Points and the Mesh view, in Memory and in Live. Its mask is a confidence: where no frame saw the
 * ground the quad is fully clear, and what shows there is the memory layer's own. It takes the sun's shadow where the object layer has one
 * (``TrackHost.receivers``). Nothing is drawn in React.
 */

/** A ground texture with its files' URLs (the moment's, as the view resolves them). */
export interface GroundProp extends Omit<SceneMeshGroundTexture, 'colour' | 'alpha'> {
  colour: string;
  alpha: string;
}

interface GroundLayerProps {
  /** The view's scenes and renderer's limits; null until the view has made them. */
  host: TrackHost | null;
  ground: GroundProp;
}

/** What the end-to-end tests read (``window.__ground``, development and test builds): whether the quad is in the scene, and its size in texels. */
export interface GroundStatus {
  drawn: boolean;
  width: number;
  height: number;
}

const publishes = import.meta.env.DEV || import.meta.env.MODE === 'test';

function publish(status: GroundStatus): void {
  if (publishes) (window as unknown as { __ground?: GroundStatus }).__ground = status;
}

function load(loader: TextureLoader, url: string, colour: boolean): Promise<Texture> {
  return loader.loadAsync(url).then((texture) => {
    texture.flipY = false; // row 0 is the picture's top, as the quad's coordinates have it
    texture.colorSpace = colour ? SRGBColorSpace : NoColorSpace;
    texture.generateMipmaps = true;
    texture.minFilter = LinearMipmapLinearFilter;
    texture.magFilter = LinearFilter;
    texture.anisotropy = GROUND_ANISOTROPY;
    return texture;
  });
}

export const GroundLayer: React.FC<GroundLayerProps> = ({ host, ground }) => {
  const { colour, alpha, origin, u, v, texel_m, width, height } = ground;
  useEffect(() => {
    const scene = host?.memory;
    if (!host || !scene) return;
    const problem = groundTextureProblem({ colour, alpha, origin, u, v, texel_m, width, height }, host.maxTexture ?? 4096);
    if (problem) {
      console.warn(`Not drawing the ground's picture: ${problem}`);
      return;
    }
    let alive = true;
    let mesh: Mesh | null = null;
    let unregister: (() => void) | undefined;
    const loader = new TextureLoader();
    const made: Texture[] = [];
    void Promise.all([load(loader, colour, true), load(loader, alpha, false)]).then(
      ([map, alphaMap]) => {
        made.push(map, alphaMap);
        if (!alive) return;
        const quad = groundQuad({ origin, u, v, texel_m, width, height });
        const geometry = new BufferGeometry();
        geometry.setAttribute('position', new BufferAttribute(quad.positions, 3));
        geometry.setAttribute('uv', new BufferAttribute(quad.uvs, 2));
        geometry.setIndex(new BufferAttribute(quad.indices, 1));
        // Blended by the confidence mask (8-bit grey, 255 where a frame saw the ground well, 0 where none did): a thinly seen fringe fades into the memory layer under it. No depth is written, so
        // that what is drawn after (the models, the veil of the shadows) is not hidden by it; it is depth tested, so that a nearer mesh or splat stands in front.
        const material = new MeshBasicMaterial({ map, alphaMap, transparent: true, depthWrite: false, side: DoubleSide, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
        mesh = new Mesh(geometry, material);
        mesh.frustumCulled = false;
        mesh.name = 'ground-picture';
        mesh.renderOrder = GROUND_RENDER_ORDER;
        scene.add(mesh);
        unregister = host.receivers?.add({ geometry, matrix: new Matrix4(), visible: () => mesh?.visible !== false });
        publish({ drawn: true, width, height });
        host.touch(1000);
      },
      (error: unknown) => console.warn("The ground's picture did not load:", error),
    );
    return () => {
      alive = false;
      unregister?.();
      if (mesh) {
        mesh.removeFromParent();
        mesh.geometry.dispose();
        (mesh.material as MeshBasicMaterial).dispose();
      }
      for (const texture of made) texture.dispose();
      publish({ drawn: false, width: 0, height: 0 });
      host.touch();
    };
  }, [host, colour, alpha, origin, u, v, texel_m, width, height]);
  return null;
};
