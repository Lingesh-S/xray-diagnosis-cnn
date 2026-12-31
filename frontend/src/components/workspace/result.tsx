import type { Prediction } from "@/lib/api";
import { readScore } from "@/lib/prediction";
import { cn, formatPercent } from "@/lib/utils";

interface ResultProps {
  prediction: Prediction;
  threshold: number;
}

export function Result({ prediction, threshold }: ResultProps) {
  const score = prediction.pneumonia_probability;
  const { isPneumonia, label, confidence } = readScore(score, threshold);
  const thresholdText = formatPercent(threshold, 0);

  return (
    <section aria-labelledby="result-title" className="animate-enter rounded-2xl border bg-surface p-5 sm:p-6">
      <h2 id="result-title" className="font-semibold">
        Prediction
      </h2>
      <div aria-live="polite">
        <p
          className={cn(
            "mt-2 text-4xl font-bold tracking-tight",
            isPneumonia ? "text-positive" : "text-negative",
          )}
        >
          {label}
        </p>
        <p className="mt-1 text-lg tabular-nums">{formatPercent(confidence)} confidence</p>
      </div>

      <div className="mt-6">
        <div className="relative h-3">
          <div className="h-full overflow-hidden rounded-full bg-surface-muted">
            <div
              className={cn(
                "h-full rounded-full transition-[width,background-color] duration-500",
                isPneumonia ? "bg-positive" : "bg-negative",
              )}
              style={{ width: `${score * 100}%` }}
            />
          </div>
          <div
            aria-hidden
            className="absolute -inset-y-1.5 w-1 -translate-x-1/2 rounded-full bg-foreground ring-2 ring-surface"
            style={{ left: `${threshold * 100}%` }}
          />
        </div>
        <p className="mt-3 text-sm text-muted-foreground">
          The pneumonia score is {formatPercent(score)}, which {isPneumonia ? "reaches" : "is below"} the{" "}
          {thresholdText} threshold.
          {!isPneumonia && score >= 0.5 && " The model leans towards pneumonia, so treat this as uncertain."}
        </p>
      </div>

      <dl className="mt-5 space-y-2 border-t pt-4 tabular-nums">
        <div className="flex justify-between">
          <dt>Pneumonia probability</dt>
          <dd className="font-semibold">{formatPercent(score)}</dd>
        </div>
        <div className="flex justify-between">
          <dt>Normal probability</dt>
          <dd className="font-semibold">{formatPercent(1 - score)}</dd>
        </div>
      </dl>
    </section>
  );
}
