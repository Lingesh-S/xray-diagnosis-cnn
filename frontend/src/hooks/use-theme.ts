import { useEffect, useState } from "react";

const STORAGE_KEY = "lungai-theme";

/** Current theme and a toggle. index.html sets the initial class before first paint. */
export function useTheme() {
  const [isDark, setIsDark] = useState(() => document.documentElement.classList.contains("dark"));

  useEffect(() => {
    document.documentElement.classList.toggle("dark", isDark);
  }, [isDark]);

  const toggle = () => {
    const next = !isDark;
    setIsDark(next);
    try {
      localStorage.setItem(STORAGE_KEY, next ? "dark" : "light");
    } catch {
      // Storage can be blocked; the theme then lasts for this visit only.
    }
  };

  return { isDark, toggle };
}
