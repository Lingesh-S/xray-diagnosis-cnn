export interface Evaluation {
  test_images: number;
  accuracy: number;
  recall: number;
  specificity: number;
  roc_auc: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  size_bytes: number;
  modified_at: string;
  default_threshold: number;
  threshold_tuned: boolean;
  evaluation: Evaluation | null;
}

export interface ModelList {
  models: ModelInfo[];
  pretrained_release: string;
}

export interface Prediction {
  model_id: string;
  label: string;
  confidence: number;
  pneumonia_probability: number;
  threshold: number;
  heatmap: { image: string; explains: string };
}

/** A failed request, with a message that can be shown as is. */
export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError("offline", "The LungAI server is not responding. Check that it is running.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) {
    // No JSON body means a proxy answered, so the Python server itself is down.
    throw new ApiError(
      body?.error?.code ?? "offline",
      body?.error?.message ?? "The LungAI server is not responding. Check that it is running.",
    );
  }
  return body as T;
}

export const fetchModels = (signal?: AbortSignal) => request<ModelList>("/api/models", { signal });

export const downloadPretrained = () => request<ModelList>("/api/models/pretrained", { method: "POST" });

export function predict(file: File, modelId: string, signal?: AbortSignal) {
  const body = new FormData();
  body.set("file", file);
  body.set("model_id", modelId);
  return request<Prediction>("/api/predictions", { method: "POST", body, signal });
}
