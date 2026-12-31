import { LoaderCircle } from "lucide-react";

import exampleHeatmap from "@/assets/example-heatmap.png";
import { CompareSlider } from "@/components/compare-slider";
import { Dropzone } from "@/components/home/dropzone";
import { ModelFacts } from "@/components/home/model-facts";
import { ModelSetup } from "@/components/home/model-setup";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import type { useModels } from "@/hooks/use-models";
import { type Sample, SAMPLE_URLS } from "@/lib/sample";

interface HomeProps {
  models: ReturnType<typeof useModels>;
  onFile: (file: File) => void;
  onSample: (sample: Sample) => void;
  imageError: string | null;
}

export function Home({ models, onFile, onSample, imageError }: HomeProps) {
  return (
    <main className="mx-auto max-w-[1440px] px-4 pt-10 pb-20 sm:px-6 sm:pt-14 lg:px-8 lg:pt-16">
      <div className="grid items-center gap-x-12 gap-y-12 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <div className="lg:max-w-2xl">
          <h1 className="text-4xl leading-[1.05] font-bold tracking-tight sm:text-5xl xl:text-6xl">
            See what the model sees in a chest X-ray
          </h1>
          <p className="mt-5 max-w-xl text-lg text-muted-foreground">
            LungAI classifies a chest X-ray as normal or pneumonia, and maps the regions behind the score. It is
            for research and education, not diagnosis.
          </p>
          <div className="mt-8">
            {imageError && (
              <Alert title="That image could not be opened" className="mb-4">
                {imageError}
              </Alert>
            )}
            <Start models={models} onFile={onFile} onSample={onSample} />
          </div>
        </div>
        <Example />
      </div>
      <div className="mt-16 lg:mt-24">
        <ModelFacts model={models.state.status === "ready" ? models.state.list.models[0] : undefined} />
      </div>
    </main>
  );
}

function Start({ models, onFile, onSample }: Omit<HomeProps, "imageError">) {
  const { state } = models;
  if (state.status === "loading") {
    return (
      <p role="status" className="flex h-52 items-center justify-center gap-3 rounded-2xl border bg-surface">
        <LoaderCircle className="size-5 animate-spin text-accent" aria-hidden />
        Connecting to the server
      </p>
    );
  }
  if (state.status === "error") {
    return (
      <Alert
        title="Cannot reach the server"
        action={
          <Button size="sm" variant="secondary" onClick={models.retry}>
            Try again
          </Button>
        }
      >
        {state.message}
      </Alert>
    );
  }
  if (state.list.models.length === 0) {
    return (
      <ModelSetup
        release={state.list.pretrained_release}
        onDownload={models.download}
        isDownloading={models.isDownloading}
        error={models.downloadError}
      />
    );
  }
  return <Dropzone onFile={onFile} onSample={onSample} />;
}

/** The sample X-ray with the heatmap that the released model produced for it. */
function Example() {
  return (
    <figure>
      <div className="relative overflow-hidden rounded-2xl bg-film">
        <img
          src={SAMPLE_URLS.pneumonia}
          alt="Chest X-ray of a child with pneumonia"
          width={1106}
          height={762}
          className="h-auto w-full"
        />
        <CompareSlider heatmap={exampleHeatmap} opacity={0.45} />
      </div>
      <figcaption className="mt-3 text-sm text-muted-foreground">
        Drag to compare the X-ray with the released model&rsquo;s heatmap. X-ray: Kermany et al., 2018, CC BY 4.0.
      </figcaption>
    </figure>
  );
}
