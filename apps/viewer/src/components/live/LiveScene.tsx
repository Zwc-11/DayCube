import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { BufferAttribute, BufferGeometry, CanvasTexture, DoubleSide, Matrix4, MeshBasicMaterial, type PerspectiveCamera, SRGBColorSpace, Texture } from 'three';
import { startView } from '../../lib/liveSheet';
import type { LiveSheet, LiveSheets } from '../../lib/useLiveSheets';

/** The view's vertical field of view, degrees: a camera's usual. The first picture is shown at the width of the
 *  video's own, and the first sheet's start (``BACK_FRACTION``) leaves it room. */
export const FOV_DEG = 60;

/** Where the video's first frame hangs, in front of the camera, which starts at the origin (``LiveWorld``). Any distance looks the same to a
 *  camera that does not move; 1 is inside the clip planes the canvas starts with. */
const FLAT_DEPTH = 1;
const FLAT_TARGET: [number, number, number] = [0, 0, -FLAT_DEPTH]; // what a drag before the first sheet turns about

/** The clip planes follow the first frame's median depth, whose unit is the model's own, not metres: a view's
 *  nearest surface is seldom under a fiftieth of its median depth, and nothing is worth drawing past fifty times it. */
const NEAR_FRACTION = 1 / 50;
const FAR_FRACTION = 50;

/** OrbitControls' automatic turn (2 is one turn in 30 s at 60 frames a second): 1 is a turn in a minute, 6 degrees
 *  a second. The first sheet's depth shows in the first second of it; a person who is about to drag is not hurried. */
const AUTO_TURN = 1;

/** The video's first frame as a picture hanging in front of the camera, as large as fits the view. */
const FlatPicture: React.FC<{ picture: HTMLCanvasElement }> = ({ picture }) => {
  const size = useThree((state) => state.size);
  const map = useMemo(() => {
    const texture = new CanvasTexture(picture);
    texture.colorSpace = SRGBColorSpace;
    return texture;
  }, [picture]);
  useEffect(() => () => map.dispose(), [map]);
  const viewHeight = 2 * FLAT_DEPTH * Math.tan((FOV_DEG * Math.PI) / 360);
  const aspect = picture.width / picture.height;
  const height = Math.min(viewHeight, (viewHeight * size.width) / size.height / aspect);
  return (
    <mesh position={[0, 0, -FLAT_DEPTH]}>
      <planeGeometry args={[height * aspect, height]} />
      <meshBasicMaterial map={map} />
    </mesh>
  );
};

/** One live frame: its sheet, textured with its picture, unlit and seen from both sides. */
const SheetMesh: React.FC<{ live: LiveSheet }> = ({ live: { sheet, bitmap } }) => {
  const parts = useMemo(() => {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(sheet.positions, 3));
    geometry.setAttribute('uv', new BufferAttribute(sheet.uvs, 2));
    geometry.setIndex(new BufferAttribute(sheet.indices, 1));
    const map = new Texture(bitmap);
    map.flipY = false; // an ImageBitmap is not flipped on upload; the sheet's v counts down from the picture's top
    map.colorSpace = SRGBColorSpace;
    map.needsUpdate = true;
    return { geometry, material: new MeshBasicMaterial({ map, side: DoubleSide }), matrix: new Matrix4().fromArray(sheet.placement) };
  }, [sheet, bitmap]);
  useEffect(() => () => {
    parts.geometry.dispose();
    parts.material.map?.dispose();
    parts.material.dispose();
  }, [parts]);
  return <mesh geometry={parts.geometry} material={parts.material} matrix={parts.matrix} matrixAutoUpdate={false} />;
};

interface LiveSceneProps extends LiveSheets {
  /** The video's first frame, decoded in the page; shown until the first sheet is. */
  picture: HTMLCanvasElement | null;
  /** Called with ``performance.now()`` once, after a frame has been rendered with a depth sheet in the scene. */
  onFirstDrawn: (at: number) => void;
}

/**
 * Inside the live view's canvas: the first frame, then the sheets; orbit controls, with a slow automatic turn
 * that stops at the first touch (it turns the sheets only: a flat picture that swings reads as broken). The
 * camera starts at the first sheet's, pulled back and up (``startView``), and is fitted again when the stage
 * changes (the windows' frame and unit are not the first frame's) unless the person has already taken it.
 */
export const LiveScene: React.FC<LiveSceneProps> = ({ picture, stage, sheets, onFirstDrawn }) => {
  const controls = useRef<React.ElementRef<typeof OrbitControls>>(null);
  const camera = useThree((state) => state.camera) as PerspectiveCamera;
  const [turning, setTurning] = useState(true);
  const drawn = useRef(false);

  useLayoutEffect(() => {
    if (!sheets.length || !turning || !controls.current) return;
    const { position, target, depth } = startView(sheets[0].sheet);
    camera.position.set(...position);
    camera.near = depth * NEAR_FRACTION;
    camera.far = depth * FAR_FRACTION;
    camera.updateProjectionMatrix();
    controls.current.target.set(...target);
    controls.current.update();
  }, [stage]); // eslint-disable-line react-hooks/exhaustive-deps

  // This runs just before the frame that draws the sheet; the next animation frame is after it.
  useFrame(() => {
    if (drawn.current || !sheets.length) return;
    drawn.current = true;
    requestAnimationFrame(() => onFirstDrawn(performance.now()));
  });

  return (
    <>
      <OrbitControls ref={controls} makeDefault target={FLAT_TARGET} autoRotate={turning && sheets.length > 0} autoRotateSpeed={AUTO_TURN} onStart={() => setTurning(false)} />
      {!sheets.length && picture && <FlatPicture picture={picture} />}
      {sheets.map((live) => (
        <SheetMesh key={live.key} live={live} />
      ))}
    </>
  );
};
