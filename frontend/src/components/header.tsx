import { Moon, Sun } from "lucide-react";

import { Logo } from "@/components/logo";
import { Button } from "@/components/ui/button";
import { useTheme } from "@/hooks/use-theme";
import { LINKS } from "@/lib/links";

const LINK =
  "rounded-lg px-3 py-2 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground max-sm:hidden";

export function Header({ onHome }: { onHome: () => void }) {
  const { isDark, toggle } = useTheme();

  return (
    <header className="border-b bg-surface">
      <div className="mx-auto flex h-16 max-w-[1440px] items-center gap-1 px-4 sm:px-6 lg:px-8">
        <button
          type="button"
          onClick={onHome}
          aria-label="LungAI home"
          className="mr-auto flex items-center gap-2.5 rounded-lg text-lg font-bold tracking-tight"
        >
          <Logo className="h-6 w-auto text-accent" />
          LungAI
        </button>
        {LINKS.map(({ label, href }) => (
          <a key={href} className={LINK} href={href} target="_blank" rel="noreferrer">
            {label}
          </a>
        ))}
        <Button
          variant="ghost"
          size="icon"
          onClick={toggle}
          aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
        >
          {isDark ? <Sun /> : <Moon />}
        </Button>
      </div>
    </header>
  );
}
