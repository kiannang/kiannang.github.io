import { awards, education } from "@/data/educationAwards";
import { Container } from "@/components/ui/container";
import { Panel } from "@/components/ui/panel";
import { SectionHeader } from "@/components/section-header";

export function EducationAwards() {
  return (
    <Container id="education">
      <SectionHeader title="Education & Awards" />

      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-4">
          {education.map((item) => (
            <Panel key={item.credential} title={item.institution} aside={item.period}>
              <h3 className="font-display text-[20px] leading-snug text-ink">{item.credential}</h3>
              {item.details.map((detail) => (
                <p key={detail} className="mt-1 text-[13px] text-muted">
                  {detail}
                </p>
              ))}
            </Panel>
          ))}
        </div>

        <Panel id="awards" title="Awards & Honors" className="self-start">
          <div className="space-y-4">
            {awards.map((award) => (
              <article key={award.title} className="border-b border-dashed border-line pb-4 last:border-b-0 last:pb-0">
                <span className="chip-monarch">{award.year}</span>
                <h3 className="mt-2 text-[14px] font-semibold leading-5 text-ink">{award.title}</h3>
                <p className="mt-1 text-[12px] leading-5 text-muted">{award.organization}</p>
                {award.note && <p className="mt-1 text-[12px] leading-5 text-muted">{award.note}</p>}
              </article>
            ))}
          </div>
        </Panel>
      </div>
    </Container>
  );
}
