import React, { useState } from 'react';
import { createPortal } from 'react-dom';
import { Clapperboard, Sparkles, X } from 'lucide-react';
import type { MomentImagined } from '@daycube/api-client';
import { imagineStatus, imaginedBadge } from '../../lib/scanWording';
import { useImagineJob } from '../../lib/useImagineJob';
import { Dialog } from '../ui';

/** What a mesh view is given of its moment's Imagined layer (docs/imagined.md). */
export interface ImaginedProp {
  /** The moment's id: its imagine job is asked after while the view is open. */
  moment: string;
  /** What a model painted where the video saw nothing; null until it has. */
  layer: MomentImagined | null;
  /** The imagine job ended well: read the moment again, its layer is in it now. */
  onMade: () => void;
}

/** The fly-through, in the app's dialog, as the video of a moment is played: a native player. */
const ImaginedClip: React.FC<{ src: string; onClose: () => void }> = ({ src, onClose }) =>
  createPortal(
    <Dialog onClose={onClose} title="Imagined fly-through" className="imagined-clip">
      <button type="button" className="imagined-clip__close icon-btn" aria-label="Close" onClick={onClose}>
        <X size={16} aria-hidden />
      </button>
      <video src={src} controls autoPlay playsInline />
      <p className="imagined-clip__line">Painted by a model where the video saw nothing</p>
    </Dialog>,
    document.body
  );

/** The Imagined switch, a sparkle: on while what a model painted is shown. The Mesh view's (here) and the Splat view's. */
export const ImaginedSwitch: React.FC<{ on: boolean; onToggle: () => void }> = ({ on, onToggle }) => (
  <button type="button" className="icon-btn icon-btn--sm" aria-label="Imagined" title="Show what the video never saw (imagined)" aria-pressed={on} onClick={onToggle}>
    <Sparkles size={15} aria-hidden />
  </button>
);

interface ImaginedBarProps {
  imagined: ImaginedProp;
  /** The layer is switched on. */
  on: boolean;
  /** Its points are in the mesh view and drawn. */
  drawn: boolean;
  /** Views that a model painted for somebody who walks (``PaintedLayer``): there are some, and some are drawn. */
  painted?: { listed: boolean; drawn: boolean };
  onToggle: () => void;
}

/**
 * Over the mesh view's corner: while a model is painting, how far it is; the toggle of the Imagined
 * layer, the badge while its points show, and the button that plays the fly-through. The same badge and switch are the painted views' in a walk.
 */
export const ImaginedBar: React.FC<ImaginedBarProps> = ({ imagined, on, drawn, painted, onToggle }) => {
  const { layer } = imagined;
  const job = useImagineJob(imagined.moment, imagined.onMade);
  const [playing, setPlaying] = useState(false);
  return (
    <div className="imagined">
      {job?.status === 'running' && (
        <span className="imagined__status" role="status">
          {imagineStatus(job.message)}
        </span>
      )}
      {painted?.drawn ? <span className="imagined__badge">Imagined</span> : layer && drawn && <span className="imagined__badge">{imaginedBadge(layer.painted_share)}</span>}
      {(layer || painted?.listed) && <ImaginedSwitch on={on} onToggle={onToggle} />}
      {layer && (
        <button type="button" className="icon-btn icon-btn--sm" aria-label="Fly-through" title="Play the imagined fly-through" onClick={() => setPlaying(true)}>
          <Clapperboard size={15} aria-hidden />
        </button>
      )}
      {layer && playing && <ImaginedClip src={layer.chase} onClose={() => setPlaying(false)} />}
    </div>
  );
};
