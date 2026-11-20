import { cn } from "@/lib/utils";

type PanelProps = {
  title?: React.ReactNode;
  aside?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
  id?: string;
};

// An embroidered patch inside a section card.
export function Panel({ title, aside, children, className, id }: PanelProps) {
  return (
    <div id={id} className={cn("stitch-panel scroll-mt-24 p-5", className)}>
      {title && (
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 text-[12px]">
          <span className="inline-flex items-center gap-1.5 font-semibold text-thread">
            <span aria-hidden className="stitch-sprig" />
            {title}
          </span>
          {aside && <span className="font-mono text-[11px] text-muted">{aside}</span>}
        </div>
      )}
      {children}
    </div>
  );
}
