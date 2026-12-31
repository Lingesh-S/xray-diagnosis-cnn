import { Slider as SliderPrimitive } from "radix-ui";
import type { ComponentProps } from "react";

import { cn } from "@/lib/utils";

type SliderProps = Omit<
  ComponentProps<typeof SliderPrimitive.Root>,
  "value" | "defaultValue" | "onValueChange"
> & {
  value: number;
  onValueChange: (value: number) => void;
  /** Text read out for the current value. */
  valueText: string;
};

/** Single-value slider. */
export function Slider({
  className,
  value,
  onValueChange,
  valueText,
  "aria-labelledby": labelledBy,
  ...props
}: SliderProps) {
  return (
    <SliderPrimitive.Root
      value={[value]}
      onValueChange={([next]) => next !== undefined && onValueChange(next)}
      className={cn(
        "relative flex h-6 w-full touch-none items-center select-none data-disabled:opacity-40",
        className,
      )}
      {...props}
    >
      <SliderPrimitive.Track className="relative h-1.5 grow overflow-hidden rounded-full bg-border">
        <SliderPrimitive.Range className="absolute h-full bg-accent" />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb
        aria-labelledby={labelledBy}
        aria-valuetext={valueText}
        className="block size-5 cursor-grab rounded-full border-2 border-accent bg-surface transition-transform hover:scale-110 active:cursor-grabbing"
      />
    </SliderPrimitive.Root>
  );
}
