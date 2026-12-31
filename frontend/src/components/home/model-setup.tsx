import { Download, LoaderCircle } from "lucide-react";

import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";

interface ModelSetupProps {
  release: string;
  onDownload: () => void;
  isDownloading: boolean;
  error: string | null;
}

/** Shown instead of the dropzone while the server has no model. */
export function ModelSetup({ release, onDownload, isDownloading, error }: ModelSetupProps) {
  return (
    <div className="rounded-2xl border bg-surface p-6 sm:p-8">
      <h2 className="text-xl font-semibold">Install a model to start</h2>
      <p className="mt-1 text-muted-foreground">
        Download the pretrained model ({release}, about 10 MB), or train your own with{" "}
        <code className="rounded bg-surface-muted px-1.5 py-0.5 text-sm text-foreground">
          python -m lungai.train
        </code>
        .
      </p>
      {error && (
        <Alert title="Download failed" className="mt-5">
          {error}
        </Alert>
      )}
      <Button size="lg" className="mt-6" onClick={onDownload} disabled={isDownloading}>
        {isDownloading ? <LoaderCircle className="animate-spin" /> : <Download />}
        {isDownloading ? "Downloading model" : "Download pretrained model"}
      </Button>
    </div>
  );
}
