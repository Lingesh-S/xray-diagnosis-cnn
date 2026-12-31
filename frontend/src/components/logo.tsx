/** Lung mark, also used as the favicon. */
export function Logo({ className }: { className?: string }) {
  return (
    <svg viewBox="4 5 24 21" className={className} fill="currentColor" aria-hidden>
      <path d="M15 6h2v9l3 2.6V12c0-1.6 1-2.6 2.2-2.6C25 9.4 27 15 27 20.5c0 3-1.3 4.5-3.3 4.5-2.3 0-3.7-1.4-3.7-3.8v-1l-4-3.4-4 3.4v1C12 23.6 10.6 25 8.3 25 6.3 25 5 23.5 5 20.5 5 15 7 9.4 9.8 9.4 11 9.4 12 10.4 12 12v5.6l3-2.6z" />
    </svg>
  );
}
