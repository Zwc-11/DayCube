/** The widest the first frame is drawn. It is on show for about a second, until the first depth sheet replaces
 *  it, so a 4K frame's pixels would be wasted. */
const MAX_WIDTH_PX = 1024;

/**
 * The video's own first frame (at 0 s), decoded in the page from the file with no server, as a canvas; null
 * when the browser cannot decode the video (a codec it lacks, or a file that is no video).
 */
export function firstFrame(file: File): Promise<HTMLCanvasElement | null> {
  return new Promise((resolve) => {
    const video = document.createElement('video');
    const url = URL.createObjectURL(file);
    const done = (canvas: HTMLCanvasElement | null) => {
      video.removeAttribute('src'); // lets go of the file
      video.load();
      URL.revokeObjectURL(url);
      resolve(canvas);
    };
    video.muted = true;
    video.preload = 'auto';
    video.onerror = () => done(null);
    video.onloadeddata = () => {
      const scale = Math.min(1, MAX_WIDTH_PX / video.videoWidth);
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      const context = canvas.getContext('2d');
      if (!context || !canvas.width || !canvas.height) return done(null);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      done(canvas);
    };
    video.src = url;
  });
}
