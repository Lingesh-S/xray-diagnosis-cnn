import { useEffect, useRef, useState } from "react";

import { Footer } from "@/components/footer";
import { Header } from "@/components/header";
import { Home } from "@/components/home/home";
import { Workspace } from "@/components/workspace/workspace";
import { useModels } from "@/hooks/use-models";
import type { ModelInfo } from "@/lib/api";
import { readImage, type XrayImage } from "@/lib/image";
import { fetchSample } from "@/lib/sample";

export function App() {
  const models = useModels();
  const [image, setImage] = useState<XrayImage | null>(null);
  const [imageError, setImageError] = useState<string | null>(null);
  const openUrl = useRef<string | null>(null);

  const show = (next: XrayImage | null) => {
    if (openUrl.current) URL.revokeObjectURL(openUrl.current);
    openUrl.current = next?.url ?? null;
    setImage(next);
  };

  // The browser's Back button leaves the workspace, as it would with a separate page.
  useEffect(() => {
    // After a reload the image is gone, so a leftover workspace entry becomes home.
    if (history.state?.workspace) history.replaceState(null, "");
    const onPopState = () => {
      setImageError(null);
      show(null);
    };
    window.addEventListener("popstate", onPopState);
    return () => window.removeEventListener("popstate", onPopState);
  }, []);

  const open = async (source: File | Promise<File>) => {
    setImageError(null);
    try {
      const next = await readImage(await source);
      if (!openUrl.current) {
        history.pushState({ workspace: true }, "");
        window.scrollTo(0, 0);
      }
      show(next);
    } catch (error) {
      setImageError(error instanceof Error ? error.message : "Something went wrong.");
    }
  };

  const goHome = () => {
    if (image) history.back();
    else window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const installed = models.state.status === "ready" ? models.state.list.models : [];

  return (
    <div className="flex min-h-svh flex-col">
      <Header onHome={goHome} />
      <div className="grow">
        {image && installed.length > 0 ? (
          <Workspace
            image={image}
            models={installed as [ModelInfo, ...ModelInfo[]]}
            imageError={imageError}
            onFile={open}
            onBack={goHome}
          />
        ) : (
          <Home models={models} onFile={open} onSample={(sample) => open(fetchSample(sample))} imageError={imageError} />
        )}
      </div>
      <Footer />
    </div>
  );
}
