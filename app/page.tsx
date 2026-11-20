import { AsciiMeadow } from "@/components/ascii-meadow";
import { ContactSection } from "@/components/contact-section";
import { EducationAwards } from "@/components/education-awards";
import { ExperienceTimeline } from "@/components/experience-timeline";
import { Footer } from "@/components/footer";
import { Hero } from "@/components/hero";
import { Navbar } from "@/components/navbar";
import { PublicationCard } from "@/components/publication-card";
import { SkillsGrid } from "@/components/skills-grid";

export default function HomePage() {
  return (
    <>
      <AsciiMeadow />
      <div data-portfolio>
        <Navbar />

        <main className="mx-auto flex w-full max-w-[860px] flex-col gap-16 px-3 pb-16 sm:px-4">
          <Hero />
          <PublicationCard />
          <ExperienceTimeline />
          <EducationAwards />
          <SkillsGrid />
          <ContactSection />
        </main>

        <Footer />
      </div>
    </>
  );
}
