import { useCallback, useEffect, useRef, useState } from "react";

import { predict, type Prediction } from "@/lib/api";

export type AnalysisState =
  | { status: "idle" }
  | { status: "running" }
  | { status: "error"; message: string }
  | { status: "done"; prediction: Prediction };

/** Runs one prediction at a time; starting another cancels the one before. */
export function useAnalysis() {
  const [state, setState] = useState<AnalysisState>({ status: "idle" });
  const current = useRef<AbortController | null>(null);

  const reset = useCallback(() => {
    current.current?.abort();
    current.current = null;
    setState({ status: "idle" });
  }, []);

  const run = useCallback(async (file: File, modelId: string) => {
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    setState({ status: "running" });
    try {
      const prediction = await predict(file, modelId, controller.signal);
      if (!controller.signal.aborted) setState({ status: "done", prediction });
    } catch (error) {
      if (controller.signal.aborted) return;
      setState({
        status: "error",
        message: error instanceof Error ? error.message : "Something went wrong.",
      });
    }
  }, []);

  useEffect(() => () => current.current?.abort(), []);

  return { state, run, reset };
}
