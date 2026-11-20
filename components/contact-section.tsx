import Link from "next/link";
import { Github, Linkedin, Mail } from "lucide-react";
import { site } from "@/data/site";
import { Container } from "@/components/ui/container";

export function ContactSection() {
  return (
    <Container id="contact" className="text-center">
      <h2 className="font-display text-[40px] leading-none tracking-[-0.03em] text-thread sm:text-[50px]">
        Get in touch
      </h2>
      <p className="mx-auto mt-3 max-w-[440px] text-[14px] leading-6 text-muted">
        Happy to talk about research, collaboration, or anything on this page.
      </p>

      <div className="mt-6 flex flex-wrap justify-center gap-2">
        <Link href={`mailto:${site.email}`} className="btn-primary">
          <Mail className="h-3.5 w-3.5" />
          {site.email}
        </Link>
        <Link href={site.links.github} target="_blank" rel="noreferrer" className="btn">
          <Github className="h-3.5 w-3.5" />
          GitHub
        </Link>
        <Link href={site.links.linkedin} target="_blank" rel="noreferrer" className="btn">
          <Linkedin className="h-3.5 w-3.5" />
          LinkedIn
        </Link>
      </div>
    </Container>
  );
}
