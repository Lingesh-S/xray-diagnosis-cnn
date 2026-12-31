import { useCallback, useEffect, useState } from "react";

import { downloadPretrained, fetchModels, type ModelList } from "@/lib/api";

export type ModelsState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; list: ModelList };

const messageOf = (error: unknown) => (error instanceof Error ? error.message : "Something went wrong.");

/** Models installed on the server, and the download of the pretrained one. */
export function useModels() {
  const [state, setState] = useState<ModelsState>({ status: "loading" });
  const [isDownloading, setIsDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const load = useCallback(async (signal?: AbortSignal) => {
    setState({ status: "loading" });
    try {
      setState({ status: "ready", list: await fetchModels(signal) });
    } catch (error) {
      if (!signal?.aborted) setState({ status: "error", message: messageOf(error) });
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void load(controller.signal);
    return () => controller.abort();
  }, [load]);

  const download = async () => {
    setIsDownloading(true);
    setDownloadError(null);
    try {
      setState({ status: "ready", list: await downloadPretrained() });
    } catch (error) {
      setDownloadError(messageOf(error));
    } finally {
      setIsDownloading(false);
    }
  };

  return { state, retry: () => void load(), download, isDownloading, downloadError };
}
