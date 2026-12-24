import React, { useState } from 'react';

/** How far the thumb goes from the middle for the full pace, pixels: half the ring, less the knob's own edge. */
const FULL_PX = 40;

/** The stick that a thumb walks with, on a screen that is touched (the style sheet hides it elsewhere). ``value`` is where it is: ahead and to the right, each -1 to 1. */
export const WalkStick: React.FC<{ value: { current: readonly [number, number] } }> = ({ value }) => {
  const [at, setAt] = useState<readonly [number, number]>([0, 0]);
  const to = (x: number, y: number): void => {
    const far = Math.max(1, Math.hypot(x, y) / FULL_PX);
    const [px, py] = [x / far, y / far];
    setAt([px, py]);
    value.current = [-py / FULL_PX, px / FULL_PX];
  };
  const follow = (e: React.PointerEvent<HTMLDivElement>): void => {
    const box = e.currentTarget.getBoundingClientRect();
    to(e.clientX - box.left - box.width / 2, e.clientY - box.top - box.height / 2);
  };
  return (
    <div
      className="walk__stick"
      role="group"
      aria-label="Walk with your thumb"
      data-testid="walk-stick"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        follow(e);
      }}
      onPointerMove={(e) => e.currentTarget.hasPointerCapture(e.pointerId) && follow(e)}
      onPointerUp={() => to(0, 0)}
      onPointerCancel={() => to(0, 0)}
    >
      <span className="walk__knob" style={{ transform: `translate(${at[0]}px, ${at[1]}px)` }} />
    </div>
  );
};
