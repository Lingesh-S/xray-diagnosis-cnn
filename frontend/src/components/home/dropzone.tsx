import { ImageUp } from "lucide-react";
import { useRef } from "react";

import { Button } from "@/components/ui/button";
import { useFileDrop } from "@/hooks/use-file-drop";
import { ACCEPTED_TYPES } from "@/lib/image";
import type { Sample } from "@/lib/sample";
import { cn } from "@/lib/utils";

interface DropzoneProps {
  onFile: (file: File) => void;
  onSample: (sample: Sample) => void;
}

export function Dropzone({ onFile, onSample }: DropzoneProps) {
  const input = useRef<HTMLInputElement>(null);
  const { isOver, dropProps } = useFileDrop(onFile);

  return (
    <div
      {...dropProps}
      className={cn(
        "rounded-2xl border-2 border-dashed border-muted-foreground/40 bg-surface p-6 transition-colors sm:p-8",
        isOver && "border-solid border-accent bg-accent-soft",
      )}
    >
      <p className="text-xl font-semibold pointer-coarse:hidden">
        {isOver ? "Drop to open it" : "Drop a chest X-ray here"}
      </p>
      <p className="hidden text-xl font-semibold pointer-coarse:block">Open a chest X-ray</p>
      <p className="mt-1 text-muted-foreground">JPEG or PNG, up to 20 MB</p>
      <Button size="lg" className="mt-6" onClick={() => input.current?.click()}>
        <ImageUp />
        Choose image
      </Button>
      <div className="mt-6 flex flex-wrap items-center gap-x-3 gap-y-2 border-t pt-5">
        <span className="text-sm text-muted-foreground">Or try a test X-ray</span>
        <Button size="sm" variant="secondary" onClick={() => onSample("pneumonia")}>
          Pneumonia
        </Button>
        <Button size="sm" variant="secondary" onClick={() => onSample("normal")}>
          Normal
        </Button>
      </div>
      <input
        ref={input}
        type="file"
        aria-label="Chest X-ray image"
        accept={ACCEPTED_TYPES.join(",")}
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = ""; // so choosing the same file again still fires
          if (file) onFile(file);
        }}
      />
    </div>
  );
}
