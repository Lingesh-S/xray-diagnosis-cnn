import { useState } from "react";

interface CompareSliderProps {
  heatmap: string;
  opacity: number;
}

/** Heatmap layer with a divider to wipe it across the X-ray underneath. */
export function CompareSlider({ heatmap, opacity }: CompareSliderProps) {
  const [position, setPosition] = useState(50);

  return (
    <>
      <img
        src={heatmap}
        alt=""
        className="absolute inset-0 size-full"
        style={{ opacity, clipPath: `inset(0 0 0 ${position}%)` }}
      />
      {/* A real range input gives dragging, touch and arrow keys for free. */}
      <input
        type="range"
        min={0}
        max={100}
        value={position}
        onChange={(event) => setPosition(Number(event.target.value))}
        aria-label="Divider between the X-ray and the heatmap"
        className="peer absolute inset-0 size-full cursor-ew-resize touch-pan-y opacity-0"
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white peer-focus-visible:w-1"
        style={{ left: `${position}%` }}
      >
        <span className="absolute top-1/2 left-1/2 flex size-9 -translate-1/2 items-center justify-center rounded-full bg-white text-film">
          <svg viewBox="0 0 20 20" className="size-5" fill="currentColor">
            <path d="M8 5v10l-5-5zM12 5v10l5-5z" />
          </svg>
        </span>
      </div>
    </>
  );
}
