import { ArrowLeft, LoaderCircle, ScanSearch } from "lucide-react";
import { useEffect, useState } from "react";

import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Result } from "@/components/workspace/result";
import { type HeatmapSettings, Settings } from "@/components/workspace/settings";
import { Viewer } from "@/components/workspace/viewer";
import { useAnalysis } from "@/hooks/use-analysis";
import type { ModelInfo } from "@/lib/api";
import type { XrayImage } from "@/lib/image";
import { defaultThreshold } from "@/lib/prediction";

interface WorkspaceProps {
  image: XrayImage;
  /** At least one model, newest first. */
  models: [ModelInfo, ...ModelInfo[]];
  imageError: string | null;
  onFile: (file: File) => void;
  onBack: () => void;
}

export function Workspace({ image, models, imageError, onFile, onBack }: WorkspaceProps) {
  const [modelId, setModelId] = useState(models[0].id);
  const [thresholds, setThresholds] = useState<Record<string, number>>({});
  const [heatmap, setHeatmap] = useState<HeatmapSettings>({ show: true, opacity: 0.4 });
  const { state, run, reset } = useAnalysis();

  const model = models.find((item) => item.id === modelId) ?? models[0];
  const threshold = thresholds[model.id] ?? defaultThreshold(model);
  const prediction = state.status === "done" ? state.prediction : null;
  const isRunning = state.status === "running";

  // A new X-ray starts over with a preview.
  useEffect(() => reset(), [image, reset]);

  const changeModel = (id: string) => {
    setModelId(id);
    // Keep the result in step with the chosen model once the user has asked for one.
    if (state.status !== "idle") void run(image.file, id);
  };

  return (
    <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6 lg:px-8">
      <div className="mb-4 flex items-center gap-2">
        <Button variant="ghost" size="icon" className="-ml-2" onClick={onBack} aria-label="Back to home">
          <ArrowLeft />
        </Button>
        <h1 className="text-xl font-bold tracking-tight whitespace-nowrap">X-ray analysis</h1>
        <p className="ml-auto text-right text-sm text-muted-foreground">Research use only<span className="max-sm:hidden">, not a diagnosis</span></p>
      </div>
      {imageError && (
        <Alert title="That image could not be opened" className="mb-4">
          {imageError}
        </Alert>
      )}
      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_23rem]">
        <Viewer
          image={image}
          heatmap={prediction?.heatmap.image ?? null}
          explains={prediction?.heatmap.explains ?? null}
          showHeatmap={heatmap.show}
          opacity={heatmap.opacity}
          isRunning={isRunning}
          onFile={onFile}
        />
        <div className="grid gap-5 md:max-lg:grid-cols-2 md:max-lg:items-start">
          {prediction ? (
            <Result prediction={prediction} threshold={threshold} />
          ) : (
            <section className="rounded-2xl border bg-surface p-5 sm:p-6">
              {state.status === "error" && (
                <Alert title="The analysis did not finish" className="mb-5">
                  {state.message}
                </Alert>
              )}
              <h2 className="font-semibold">{isRunning ? "Analyzing the X-ray" : "Check the image"}</h2>
              <p role="status" className="mt-1 text-muted-foreground">
                {isRunning
                  ? "Scoring the image and building the heatmap. The first run can take a few seconds while the model loads."
                  : "Make sure this is a frontal chest X-ray, then run the model."}
              </p>
              <Button
                size="lg"
                className="mt-5 w-full"
                disabled={isRunning}
                onClick={() => void run(image.file, model.id)}
              >
                {isRunning ? <LoaderCircle className="animate-spin" /> : <ScanSearch />}
                {isRunning ? "Analyzing" : state.status === "error" ? "Try again" : "Analyze X-ray"}
              </Button>
            </section>
          )}
          <Settings
            models={models}
            model={model}
            onModelChange={changeModel}
            threshold={threshold}
            onThresholdChange={(value) => setThresholds((all) => ({ ...all, [model.id]: value }))}
            heatmap={heatmap}
            onHeatmapChange={setHeatmap}
          />
        </div>
      </div>
    </main>
  );
}
