import { LINKS } from "@/lib/links";

export function Footer() {
  return (
    <footer className="border-t">
      <div className="mx-auto max-w-[1440px] px-4 py-5 text-sm text-muted-foreground sm:px-6 lg:px-8">
        <p>
          <strong className="font-semibold text-foreground">Research use only.</strong> LungAI is an
          educational project, not a medical device. Do not use it for diagnosis.
        </p>
        {/* On wider screens these are in the header. */}
        <nav aria-label="Links" className="mt-3 flex gap-6 sm:hidden">
          {LINKS.map(({ label, href }) => (
            <a
              key={href}
              href={href}
              target="_blank"
              rel="noreferrer"
              className="py-2 font-medium text-foreground"
            >
              {label}
            </a>
          ))}
        </nav>
      </div>
    </footer>
  );
}
