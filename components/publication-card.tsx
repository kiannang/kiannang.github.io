import Link from "next/link";
import { ArrowUpRight } from "lucide-react";
import { publications } from "@/data/publications";
import { site } from "@/data/site";
import { Container } from "@/components/ui/container";
import { SectionHeader } from "@/components/section-header";

// Bold "K. Ng" in an author list.
function Authors({ authors }: { authors: string }) {
  const parts = authors.split("K. Ng");
  return (
    <>
      {parts.map((part, i) => (
        <span key={i}>
          {part}
          {i < parts.length - 1 && <strong className="font-semibold text-ink">K. Ng</strong>}
        </span>
      ))}
    </>
  );
}

export function PublicationCard() {
  return (
    <Container id="publications">
      <SectionHeader title="Publications" />

      <ol className="space-y-6">
        {publications.map((pub) => (
          <li key={pub.title} className="grid gap-3 sm:grid-cols-[120px_1fr]">
            <div className="flex flex-wrap items-start gap-1.5 sm:flex-col">
              <span className="chip-monarch">{pub.venue}</span>
              {pub.status && <span className="chip">{pub.status}</span>}
            </div>
            <div>
              <h3 className="font-display text-[21px] leading-snug tracking-[-0.01em] text-ink">{pub.title}</h3>
              <p className="mt-1.5 text-[13px] leading-5 text-muted">
                <Authors authors={pub.authors} />
              </p>
              <p className="mt-1 text-[12px] italic text-muted">{pub.fullVenue}</p>
              {pub.link && (
                <Link
                  href={pub.link}
                  target="_blank"
                  rel="noreferrer"
                  className="link mt-2 inline-flex items-center gap-1 text-[13px]"
                >
                  Read the paper <ArrowUpRight className="h-3.5 w-3.5" />
                </Link>
              )}
            </div>
          </li>
        ))}
      </ol>

      <p className="mt-6 text-[12px] text-muted">
        Full list in my{" "}
        <Link href={site.cv} target="_blank" className="link">
          CV
        </Link>
        .
      </p>
    </Container>
  );
}
