import type { ModelInfo } from "./api";

export const MIN_THRESHOLD = 0.05;
export const MAX_THRESHOLD = 0.95;

export interface Reading {
  isPneumonia: boolean;
  label: "Pneumonia" | "Normal";
  confidence: number;
}

/**
 * Apply the threshold to a score. Same rule as `interpret` in `lungai/predict.py`, repeated
 * here so that moving the threshold updates the result without another request.
 */
export function readScore(probability: number, threshold: number): Reading {
  const isPneumonia = probability >= threshold;
  return {
    isPneumonia,
    label: isPneumonia ? "Pneumonia" : "Normal",
    confidence: isPneumonia ? probability : 1 - probability,
  };
}

/** The model's saved threshold, on the slider's scale. */
export function defaultThreshold(model: ModelInfo) {
  const rounded = Math.round(model.default_threshold * 100) / 100;
  return Math.min(MAX_THRESHOLD, Math.max(MIN_THRESHOLD, rounded));
}
