import React, { useCallback, useEffect, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { X } from 'lucide-react';
import { backendBridge } from '../../lib/backendBridge';
import { useLiveSheets } from '../../lib/useLiveSheets';
import { FOV_DEG, LiveScene } from './LiveScene';

interface LiveWorldProps {
  /** The video's first frame, decoded in the page; null until it is, or when the browser cannot. */
  picture: HTMLCanvasElement | null;
  /** The scan's job, once the upload has made one: the live frames are asked for from then on. */
  jobId: string | null;
  /** ``performance.now()`` at the drop or the choice of the file: where the latency that counts starts. */
  startedAt: number;
  /** Hides the view; the scan goes on. */
  onClose: () => void;
}

/** What the end-to-end tests read (``window.__live``): nothing but counts and a time. */
interface LiveStatus {
  /** Milliseconds from the drop to the first depth sheet drawn; null until then. */
  firstMs: number | null;
  /** The sheets in the scene. */
  frames: number;
  stage: 'none' | 'first' | 'windows';
}

/**
 * The world of a video being scanned, drawn as it is made (docs/live.md): at once the video's own first frame,
 * then the first depth sheet as soon as the server has one, then every keyframe as the scan grows. It covers the
 * window until the scan ends (the view is closed by its owner) or the person hides it.
 */
const LiveWorld: React.FC<LiveWorldProps> = ({ picture, jobId, startedAt, onClose }) => {
  const { stage, sheets } = useLiveSheets(jobId);
  const [firstMs, setFirstMs] = useState<number | null>(null);

  const firstDrawn = useCallback(
    (at: number) => {
      const ms = Math.round(at - startedAt);
      setFirstMs(ms);
      // A measure: that it is not kept must not touch the view.
      if (jobId) backendBridge.liveSeen(jobId, ms).catch(() => undefined);
    },
    [jobId, startedAt],
  );

  useEffect(() => {
    (window as unknown as { __live?: LiveStatus }).__live = { firstMs, frames: sheets.length, stage };
  }, [firstMs, sheets.length, stage]);

  return (
    <div className="live-world" role="region" aria-label="Live world" data-stage={stage === 'none' ? 'local' : stage}>
      {/* The camera starts at the origin with clip planes for the picture 1 away; the first sheet fits them (LiveScene).
          Flat: no tone mapping, so a picture shows in its own colours. Drawn on demand: while nothing moves nothing is drawn. */}
      <Canvas flat frameloop="demand" dpr={[1, 2]} camera={{ fov: FOV_DEG, near: 0.01, far: 100, position: [0, 0, 0] }}>
        <LiveScene picture={picture} stage={stage} sheets={sheets} onFirstDrawn={firstDrawn} />
      </Canvas>
      <span className="live-world__badge">Live · depth estimate</span>
      <button type="button" className="live-world__close icon-btn" aria-label="Close" onClick={onClose}>
        <X size={16} aria-hidden />
      </button>
    </div>
  );
};

export default LiveWorld;
