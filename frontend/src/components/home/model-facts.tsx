import type { ModelInfo } from "@/lib/api";
import { formatPercent } from "@/lib/utils";

const LIMITS = [
  "It was trained only on children aged 1 to 5 from one hospital, so results on adults are unknown.",
  "It only knows normal and pneumonia, and gives one of the two for any image, even one that is not a chest X-ray.",
  "The heatmap shows what influenced the score. It does not locate disease, and can light up markers or image edges.",
];

export function ModelFacts({ model }: { model: ModelInfo | undefined }) {
  const evaluation = model?.evaluation;

  return (
    <div className="grid gap-x-16 gap-y-14 border-t pt-14 lg:grid-cols-2 lg:pt-20">
      {evaluation && (
        <section aria-labelledby="results-title">
          <h2 id="results-title" className="text-2xl font-bold tracking-tight sm:text-3xl">
            Tested on {evaluation.test_images} unseen X-rays
          </h2>
          <p className="mt-3 max-w-prose text-muted-foreground">
            {model.name} on the official test set. It is tuned to miss few pneumonia cases, which costs some
            false alarms.
          </p>
          <dl className="mt-8 grid grid-cols-2 gap-x-8 gap-y-7">
            <Fact value={formatPercent(evaluation.recall)} label="of pneumonia cases caught" />
            <Fact value={formatPercent(evaluation.specificity)} label="of normal X-rays cleared" />
            <Fact value={formatPercent(evaluation.accuracy)} label="accuracy overall" />
            <Fact value={evaluation.roc_auc.toFixed(3)} label="ROC-AUC" />
          </dl>
        </section>
      )}
      <section aria-labelledby="limits-title">
        <h2 id="limits-title" className="text-2xl font-bold tracking-tight sm:text-3xl">
          What it cannot tell you
        </h2>
        <ul className="mt-6 max-w-prose space-y-5">
          {LIMITS.map((limit) => (
            <li key={limit}>{limit}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}

function Fact({ value, label }: { value: string; label: string }) {
  return (
    <div className="flex flex-col-reverse justify-end">
      <dt className="mt-1 text-muted-foreground">{label}</dt>
      <dd className="text-4xl font-bold tracking-tight tabular-nums sm:text-5xl">{value}</dd>
    </div>
  );
}
