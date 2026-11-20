import Link from "next/link";
import { site } from "@/data/site";

const navItems = [
  { href: "/#publications", label: "Publications" },
  { href: "/#experience", label: "Experience" },
  { href: "/#education", label: "Education" },
  { href: "/#skills", label: "Skills" },
  { href: "/#contact", label: "Contact" },
];

export function Navbar() {
  return (
    <header
      data-meadow-cover
      className="fixed inset-x-0 top-3 z-50 mx-auto flex w-[calc(100%-24px)] max-w-[860px] items-center gap-4 rounded-full border border-white/70 bg-paper/90 py-2 pl-5 pr-2 shadow-[0_8px_30px_rgba(5,15,5,0.35)] backdrop-blur"
    >
      <Link href="/#home" className="shrink-0 font-display text-[20px] italic leading-none text-ink">
        Kianna Ng
      </Link>
      <nav aria-label="Sections" className="no-scrollbar ml-auto flex items-center gap-1 overflow-x-auto">
        {navItems.map((item) => (
          <Link
            key={item.href}
            href={item.href}
            className="hidden shrink-0 rounded-full px-3 py-1.5 text-[13px] sm:inline-flex text-muted transition-colors hover:bg-lavenderSoft hover:text-lavender"
          >
            {item.label}
          </Link>
        ))}
        <Link href={site.cv} target="_blank" className="btn-primary ml-1 shrink-0 py-1.5">
          CV
        </Link>
      </nav>
    </header>
  );
}
