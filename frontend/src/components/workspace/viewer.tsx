import { Columns2, ImageUp, Layers2, SquareSplitHorizontal } from "lucide-react";
import { type CSSProperties, type ReactNode, useRef, useState } from "react";

import { CompareSlider } from "@/components/compare-slider";
import { Button } from "@/components/ui/button";
import { Segmented } from "@/components/ui/segmented";
import { useFileDrop } from "@/hooks/use-file-drop";
import { ACCEPTED_TYPES, type XrayImage } from "@/lib/image";
import { cn, formatBytes } from "@/lib/utils";

type View = "overlay" | "compare" | "side-by-side";

const VIEWS = [
  { value: "overlay" as const, label: "Overlay", icon: <Layers2 /> },
  { value: "compare" as const, label: "Compare", icon: <SquareSplitHorizontal /> },
  { value: "side-by-side" as const, label: "Side by side", icon: <Columns2 /> },
];

interface ViewerProps {
  image: XrayImage;
  /** Heatmap data URL once there is a result. */
  heatmap: string | null;
  explains: string | null;
  showHeatmap: boolean;
  opacity: number;
  isRunning: boolean;
  onFile: (file: File) => void;
}

export function Viewer({ image, heatmap, explains, showHeatmap, opacity, isRunning, onFile }: ViewerProps) {
  const [view, setView] = useState<View>("overlay");
  const input = useRef<HTMLInputElement>(null);
  const { isOver, dropProps } = useFileDrop(onFile);
  const layer = showHeatmap ? heatmap : null;
  const sideBySide = layer !== null && view === "side-by-side";

  return (
    <section
      aria-label="X-ray viewer"
      {...dropProps}
      className="relative overflow-hidden rounded-2xl border border-film-border bg-film text-film-foreground"
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3 px-4 py-3">
        <div className="mr-auto min-w-0">
          <p className="max-w-64 truncate text-sm font-semibold" title={image.file.name}>
            {image.file.name}
          </p>
          <p className="text-sm text-film-muted">
            {image.width} × {image.height}, {formatBytes(image.file.size)}
          </p>
        </div>
        {heatmap && (
          <div className="max-md:order-last max-md:w-full">
            <Segmented
              label="Heatmap view"
              value={view}
              onValueChange={setView}
              options={VIEWS}
              disabled={!showHeatmap}
            />
          </div>
        )}
        <Button variant="film" size="sm" onClick={() => input.current?.click()}>
          <ImageUp />
          Replace
        </Button>
        <input
          ref={input}
          type="file"
          aria-label="Replace the X-ray"
          accept={ACCEPTED_TYPES.join(",")}
          className="hidden"
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = "";
            if (file) onFile(file);
          }}
        />
      </div>

      <div className={cn("grid gap-3 px-4", sideBySide && "sm:grid-cols-2")}>
        <Film image={image} half={sideBySide}>
          {layer && view === "overlay" && <HeatLayer src={layer} opacity={opacity} />}
          {layer && view === "compare" && <CompareSlider heatmap={layer} opacity={opacity} />}
          {isRunning && (
            <div aria-hidden className="absolute inset-0 overflow-hidden bg-film/40">
              <div className="absolute inset-x-0 h-0.5 animate-scan bg-white" />
            </div>
          )}
        </Film>
        {sideBySide && (
          <Film image={image} half>
            <HeatLayer src={layer} opacity={opacity} />
          </Film>
        )}
      </div>

      <div className="flex min-h-14 flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 text-sm text-film-muted">
        {layer ? (
          <>
            <span className="flex items-center gap-2.5">
              Less influence
              <span aria-hidden className="h-2 w-28 rounded-full bg-heat-scale" />
              More
            </span>
            <span>Regions behind the {explains?.toLowerCase()} score</span>
          </>
        ) : (
          <span>{heatmap ? "Heatmap hidden" : isRunning ? "Analyzing" : "Ready to analyze"}</span>
        )}
      </div>

      {isOver && (
        <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center bg-film/85 text-xl font-semibold">
          Drop to replace the X-ray
        </div>
      )}
    </section>
  );
}

interface FilmProps {
  image: XrayImage;
  half?: boolean;
  children?: ReactNode;
}

/** The X-ray at its own aspect ratio, as large as the viewer allows, with layers on top. */
function Film({ image, half, children }: FilmProps) {
  return (
    <div
      className={cn(
        "relative mx-auto w-[min(100%,calc(var(--film-height)*var(--film-ratio)))] overflow-hidden rounded-lg [--film-height:62svh] lg:[--film-height:calc(100svh-17rem)]",
        half && "self-center",
      )}
      style={
        {
          "--film-ratio": image.width / image.height,
          aspectRatio: `${image.width} / ${image.height}`,
        } as CSSProperties
      }
    >
      {/* The model ignores EXIF rotation, so the picture must too or the heatmap would not line up. */}
      <img src={image.url} alt="Chest X-ray" className="size-full [image-orientation:none]" />
      {children}
    </div>
  );
}

function HeatLayer({ src, opacity }: { src: string; opacity: number }) {
  return (
    <img
      src={src}
      alt="Grad-CAM heatmap over the chest X-ray"
      className="absolute inset-0 size-full"
      style={{ opacity }}
    />
  );
}
