import Link from "next/link";

type SectionHeaderProps = {
  label?: string;
  // Legacy prop from an earlier design; no longer rendered.
  description?: string;
  title: string;
};

export function SectionHeader({ label, title }: SectionHeaderProps) {
  return (
    <div className="mb-6 flex items-end justify-between gap-4 border-b-[1.5px] border-dashed border-thread/40 pb-3">
      <div>
        {label && <p className="kicker mb-1">{label}</p>}
        <h2 className="font-display text-[34px] leading-none tracking-[-0.02em] text-thread sm:text-[40px]">{title}</h2>
      </div>
      <Link href="/#home" className="mb-1 shrink-0 font-mono text-[11px] text-muted hover:text-thread">
        back to top &uarr;
      </Link>
    </div>
  );
}
