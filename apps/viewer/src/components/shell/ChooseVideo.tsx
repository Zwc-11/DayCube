import React, { useRef } from 'react';
import { Film } from 'lucide-react';
import { preloadLiveWorld, useScanVideos } from './VideoDrop';

const LABEL = 'Make a world from a video';

/** An icon button that opens the file chooser; the video chosen is scanned as one dropped on the window is. */
export const ChooseVideo: React.FC = () => {
  const scan = useScanVideos();
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <button
        type="button"
        className="icon-btn"
        aria-label={LABEL}
        title={LABEL}
        onPointerEnter={preloadLiveWorld}
        onFocus={preloadLiveWorld}
        onClick={() => input.current?.click()}
      >
        <Film size={15} />
      </button>
      <input
        ref={input}
        type="file"
        accept="video/*"
        hidden
        onChange={(event) => {
          scan(event.target.files ?? []);
          event.target.value = ''; // the same file can be chosen again
        }}
      />
    </>
  );
};
