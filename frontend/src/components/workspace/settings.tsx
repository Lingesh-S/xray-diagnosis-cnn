import { RotateCcw } from "lucide-react";
import { type ReactNode, useId } from "react";

import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import type { ModelInfo } from "@/lib/api";
import { defaultThreshold, MAX_THRESHOLD, MIN_THRESHOLD } from "@/lib/prediction";
import { formatBytes, formatPercent } from "@/lib/utils";

export interface HeatmapSettings {
  show: boolean;
  opacity: number;
}

interface SettingsProps {
  models: ModelInfo[];
  model: ModelInfo;
  onModelChange: (id: string) => void;
  threshold: number;
  onThresholdChange: (threshold: number) => void;
  heatmap: HeatmapSettings;
  onHeatmapChange: (heatmap: HeatmapSettings) => void;
}

export function Settings({
  models,
  model,
  onModelChange,
  threshold,
  onThresholdChange,
  heatmap,
  onHeatmapChange,
}: SettingsProps) {
  const id = useId();
  const saved = defaultThreshold(model);

  return (
    <section aria-labelledby={`${id}-title`} className="rounded-2xl border bg-surface p-5 sm:p-6">
      <h2 id={`${id}-title`} className="font-semibold">
        Settings
      </h2>

      <div className="mt-4">
        <label id={`${id}-model`} htmlFor={`${id}-model-trigger`} className="text-sm font-medium">
          Model
        </label>
        <Select value={model.id} onValueChange={onModelChange}>
          <SelectTrigger id={`${id}-model-trigger`} className="mt-2">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {models.map((item) => (
              <SelectItem
                key={item.id}
                value={item.id}
                detail={`${item.id}.keras, ${formatBytes(item.size_bytes)}`}
              >
                {item.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>

      <Row label="Pneumonia threshold" labelId={`${id}-threshold`} value={formatPercent(threshold, 0)}>
        <Slider
          aria-labelledby={`${id}-threshold`}
          valueText={formatPercent(threshold, 0)}
          min={MIN_THRESHOLD}
          max={MAX_THRESHOLD}
          step={0.01}
          value={threshold}
          onValueChange={onThresholdChange}
        />
        <p className="mt-1 text-sm text-muted-foreground">
          Scores at or above this are labelled pneumonia.{" "}
          {threshold === saved &&
            (model.threshold_tuned
              ? "This is the value tuned on the validation set."
              : "This model has no tuned value, so it starts at 50%.")}
        </p>
        {threshold !== saved && (
          <Button variant="ghost" size="sm" className="mt-1 -ml-3" onClick={() => onThresholdChange(saved)}>
            <RotateCcw />
            Reset to {formatPercent(saved, 0)}
          </Button>
        )}
      </Row>

      <div className="mt-6 flex items-center justify-between border-t pt-5">
        <label htmlFor={`${id}-heatmap`} className="text-sm font-medium">
          Grad-CAM heatmap
        </label>
        <Switch
          id={`${id}-heatmap`}
          checked={heatmap.show}
          onCheckedChange={(show) => onHeatmapChange({ ...heatmap, show })}
        />
      </div>
      <Row label="Heatmap opacity" labelId={`${id}-opacity`} value={formatPercent(heatmap.opacity, 0)}>
        <Slider
          aria-labelledby={`${id}-opacity`}
          valueText={formatPercent(heatmap.opacity, 0)}
          min={0.1}
          max={0.9}
          step={0.05}
          value={heatmap.opacity}
          onValueChange={(opacity) => onHeatmapChange({ ...heatmap, opacity })}
          disabled={!heatmap.show}
        />
      </Row>
    </section>
  );
}

interface RowProps {
  label: string;
  labelId: string;
  value: string;
  children: ReactNode;
}

function Row({ label, labelId, value, children }: RowProps) {
  return (
    <div className="mt-5">
      <div className="mb-1 flex justify-between text-sm">
        <span id={labelId} className="font-medium">
          {label}
        </span>
        <span className="font-semibold tabular-nums">{value}</span>
      </div>
      {children}
    </div>
  );
}
