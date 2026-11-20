import { experience } from "@/data/experience";
import { Container } from "@/components/ui/container";
import { SectionHeader } from "@/components/section-header";

export function ExperienceTimeline() {
  return (
    <Container id="experience">
      <SectionHeader title="Experience" />

      <ol className="relative space-y-8 border-l-[1.5px] border-dashed border-[#9cb487] pl-6 sm:ml-[132px]">
        {experience.map((item) => (
          <li key={`${item.organization}-${item.title}`} className="relative">
            <span className="absolute -left-[30px] top-[7px] h-[11px] w-[11px] rounded-full border-2 border-linen bg-[#e47f9f] ring-1 ring-[#e47f9f]/40" />
            <p className="font-mono text-[11px] text-muted sm:absolute sm:-left-[158px] sm:top-[3px] sm:w-[118px] sm:text-right">
              {item.period}
            </p>
            <h3 className="mt-1 font-display text-[22px] leading-tight tracking-[-0.01em] text-ink sm:mt-0">
              {item.title}
            </h3>
            <p className="text-[13px] text-lavender">{item.organization}</p>

            <ul className="mt-3 space-y-1.5 text-[14px] leading-6">
              {item.bullets.map((bullet) => (
                <li key={bullet} className="flex gap-2">
                  <span className="mt-[9px] h-1 w-1 shrink-0 rounded-full bg-muted" />
                  <span>{bullet}</span>
                </li>
              ))}
            </ul>

            {item.tags.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-1.5">
                {item.tags.map((tag) => (
                  <span key={tag} className="rounded-full border border-dashed border-[#9cb487] bg-[#f1f5ea] px-2.5 py-0.5 text-[11px] text-muted">
                    {tag}
                  </span>
                ))}
              </div>
            )}
          </li>
        ))}
      </ol>
    </Container>
  );
}
