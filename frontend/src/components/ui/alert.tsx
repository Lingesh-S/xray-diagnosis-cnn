import { CircleAlert } from "lucide-react";
import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

interface AlertProps {
  title: string;
  children?: ReactNode;
  action?: ReactNode;
  className?: string;
}

export function Alert({ title, children, action, className }: AlertProps) {
  return (
    <div
      role="alert"
      className={cn("flex animate-enter gap-3 rounded-xl bg-danger-soft p-4 text-sm", className)}
    >
      <CircleAlert className="mt-0.5 size-4 shrink-0 text-danger" aria-hidden />
      <div className="min-w-0 grow">
        <p className="font-semibold">{title}</p>
        {children && <p className="mt-0.5 break-words">{children}</p>}
        {action && <div className="mt-3">{action}</div>}
      </div>
    </div>
  );
}
