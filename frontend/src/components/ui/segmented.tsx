import { ToggleGroup } from "radix-ui";
import type { ReactNode } from "react";

interface SegmentedProps<T extends string> {
  label: string;
  value: T;
  onValueChange: (value: T) => void;
  options: { value: T; label: string; icon: ReactNode }[];
  disabled?: boolean;
}

/** Pick one of a few views. Sits on the dark film surface. */
export function Segmented<T extends string>({
  label,
  value,
  onValueChange,
  options,
  disabled,
}: SegmentedProps<T>) {
  return (
    <ToggleGroup.Root
      type="single"
      aria-label={label}
      value={value}
      disabled={disabled}
      // Radix sends "" when the active item is pressed again; one view always stays selected.
      onValueChange={(next) => next && onValueChange(next as T)}
      className="inline-flex rounded-lg bg-film-border p-1 data-disabled:opacity-40"
    >
      {options.map((option) => (
        <ToggleGroup.Item
          key={option.value}
          value={option.value}
          className="flex h-8 items-center gap-1.5 rounded-md px-3 text-sm font-medium text-film-muted transition-colors hover:text-film-foreground data-[state=on]:bg-film-foreground data-[state=on]:text-film [&_svg]:size-4"
        >
          <span className="max-sm:hidden">{option.icon}</span>
          {option.label}
        </ToggleGroup.Item>
      ))}
    </ToggleGroup.Root>
  );
}
