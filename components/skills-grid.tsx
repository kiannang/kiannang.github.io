import { activities, skillGroups } from "@/data/skills";
import { Container } from "@/components/ui/container";
import { Panel } from "@/components/ui/panel";
import { SectionHeader } from "@/components/section-header";

export function SkillsGrid() {
  return (
    <Container id="skills">
      <SectionHeader title="Skills & Activities" />

      <div className="grid gap-4 sm:grid-cols-2">
        {skillGroups.map((group) => (
          <Panel key={group.title} title={group.title}>
            <div className="flex flex-wrap gap-1.5">
              {group.items.map((item) => (
                <span key={item} className="chip">
                  {item}
                </span>
              ))}
            </div>
          </Panel>
        ))}

        <Panel id="activities" title="Activities">
          <ul className="space-y-1 text-[13px] leading-5">
            {activities.map((item) => (
              <li key={item.role}>
                <span className="font-semibold">{item.role}</span>
                <span className="text-muted"> &middot; {item.organization}</span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </Container>
  );
}
