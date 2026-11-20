import Image from "next/image";
import Link from "next/link";
import { Trophy } from "lucide-react";
import { awards } from "@/data/educationAwards";
import { site } from "@/data/site";

// The greeting, typed out a letter at a time. `hi` segments are highlighted.
const greeting: { text: string; hi?: boolean }[] = [
  { text: "Hi! I'm a PhD student in the " },
  { text: site.lab, hi: true },
  { text: ", taking research " },
  { text: "one day at a time", hi: true },
  { text: "." },
];

const LETTER_MS = 28;

function TypedGreeting() {
  let i = 0;
  return (
    <p className="typewriter" aria-label={greeting.map((g) => g.text).join("")}>
      {greeting.flatMap((seg, s) =>
        [...seg.text].map((ch, c) => (
          <span
            key={`${s}-${c}`}
            aria-hidden
            className={seg.hi ? "text-[#2fa8c9]" : undefined}
            style={{ animationDelay: `${300 + i++ * LETTER_MS}ms` }}
          >
            {ch}
          </span>
        )),
      )}
    </p>
  );
}

const choices = [
  { label: "See my work", href: "/#publications" },
  { label: "Read my CV", href: site.cv, external: true },
  { label: "Say hello", href: `mailto:${site.email}` },
];

export function Hero() {
  const award = awards[0];

  return (
    <section id="home" className="flex min-h-[100svh] flex-col items-center justify-center pb-10 pt-24">
      <div className="relative h-[120px] w-[120px] overflow-hidden rounded-full border-[5px] border-[#fdf8e4] shadow-[0_8px_24px_rgba(5,15,5,0.45)]">
        <Image
          src="/images/kianna_headshot_square.jpg"
          alt="Kianna Ng"
          fill
          className="object-cover"
          sizes="120px"
          priority
        />
      </div>

      <div className="dialogue mt-8 w-full max-w-[620px] px-8 pb-12 pt-10 sm:px-14 sm:pb-14 sm:pt-12">
        <h1 className="dialogue-name">{site.name}</h1>

        <div className="text-center text-[20px] font-semibold leading-snug text-[#7a6a4f] sm:text-[24px]">
          <TypedGreeting />
        </div>

        <div className="mt-5 flex flex-wrap justify-center gap-1.5">
          {site.researchInterests.map((interest) => (
            <span key={interest} className="chip">
              {interest}
            </span>
          ))}
        </div>

        <span aria-hidden className="dialogue-caret" />
      </div>

      {/* Reply options, like picking a response in a conversation. */}
      <nav
        aria-label="Quick links"
        className="dialogue -mt-3 ml-auto mr-2 flex flex-col gap-0.5 px-7 py-4 sm:mr-[calc(50%-300px)]"
      >
        {choices.map((choice) => (
          <Link
            key={choice.label}
            href={choice.href}
            target={choice.external ? "_blank" : undefined}
            className="group flex items-center gap-2 rounded-full px-2 py-0.5 text-[15px] font-semibold text-[#7a6a4f] transition-colors hover:text-[#2fa8c9]"
          >
            <span aria-hidden className="text-[#f2c230] opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100">
              &#9654;
            </span>
            {choice.label}
          </Link>
        ))}
      </nav>

      <Link
        href="/#awards"
        data-meadow-cover
        className="mt-6 flex items-start gap-2 rounded-full bg-blush px-4 py-1.5 text-[13px] leading-5 text-blushInk shadow-[0_6px_20px_rgba(5,15,5,0.3)] transition-colors hover:bg-[#f8d3df]"
      >
        <Trophy className="mt-0.5 h-4 w-4 shrink-0" />
        <span>
          <span className="font-semibold">Latest:</span> {award.title} ({award.year})
        </span>
      </Link>

      <p
        data-meadow-cover
        className="mt-4 rounded-full bg-paper/85 px-4 py-1.5 font-mono text-[11px] text-muted shadow-[0_6px_20px_rgba(5,15,5,0.3)]"
      >
        scroll &darr;
        <span className="hidden [@media(hover:hover)]:inline">
          {" "}
          &nbsp;&middot;&nbsp; <span data-hint="start">try catching a butterfly</span>
          <span data-hint="done">you made a difference &#10022;</span>
        </span>
      </p>
    </section>
  );
}
