import React from 'react';
import { Camera, MoveDownLeft, MoveUp } from 'lucide-react';
import { STANDS, type Stand } from '../../lib/meshStand';

/** Where the mesh view's camera stands (``lib/meshStand.ts``): on the phone, behind it, above it. */
const ICONS = { camera: Camera, behind: MoveDownLeft, above: MoveUp } as const;
const NAMES = { camera: 'Camera', behind: 'Behind', above: 'Above' } as const;

interface StandButtonsProps {
  stand: Stand;
  /** The camera follows the phone; while it is freed (dragged) no stand is the current one. */
  following: boolean;
  /** A stand was picked: the camera goes there and follows again. */
  onPick: (stand: Stand) => void;
}

export const StandButtons: React.FC<StandButtonsProps> = ({ stand, following, onPick }) => (
  <div className="seg seg--sm" role="group" aria-label="Stand">
    {STANDS.map((s) => {
      const Icon = ICONS[s];
      return (
        <button key={s} type="button" className="seg__item seg__item--icon" aria-label={NAMES[s]} title={NAMES[s]} aria-pressed={following && stand === s} onClick={() => onPick(s)}>
          <Icon size={14} aria-hidden />
        </button>
      );
    })}
  </div>
);
