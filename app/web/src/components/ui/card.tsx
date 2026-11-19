import type { HTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/utils";

export function Card({ className, ...props }: HTMLAttributes<HTMLElement>) {
  return <section data-box="card" className={cn("min-w-0 rounded-2xl border border-line bg-surface shadow-card", className)} {...props} />;
}

/** A card's title row: a title, an optional description under it, actions on the right. */
export function CardHeader({ title, description, actions, className }: {
  title: ReactNode; description?: ReactNode; actions?: ReactNode; className?: string;
}) {
  return (
    <header className={cn("flex flex-wrap items-start justify-between gap-x-6 gap-y-3 px-6 pt-5", className)}>
      <div className="min-w-0 max-w-[75ch]">
        <h2 className="text-base font-semibold text-ink">{title}</h2>
        {description && <p className="mt-0.5 text-sm text-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  );
}

export function Badge({ children, tone = "neutral", className, ...rest }: { children: ReactNode; tone?: "neutral" | "tuned" | "loss" | "accent"; className?: string } & HTMLAttributes<HTMLSpanElement>) {
  const tones = {
    neutral: "border-line text-muted",
    tuned: "border-oneshot/50 text-[#00704f]",
    loss: "border-ink bg-ink text-bg",
    accent: "border-accent/40 text-[#a84800]",
  };
  return <span className={cn("inline-flex h-5 items-center rounded-md border px-1.5 text-sm font-medium leading-none", tones[tone], className)} {...rest}>{children}</span>;
}
