import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./data/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        meadow: "var(--meadow)",
        // Hex rather than var() so opacity modifiers like bg-paper/90 work.
        paper: "#fbf7ee",
        ink: "var(--ink)",
        muted: "var(--muted)",
        line: "var(--line)",
        lavender: "#7457ad",
        lavenderSoft: "var(--lavender-soft)",
        monarch: "var(--monarch)",
        monarchSoft: "var(--monarch-soft)",
        leaf: "var(--leaf)",
        thread: "#5468a6",
        blush: "#fbe3ea",
        blushInk: "#b4506f",
        linen: "#fbf6ea",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "Menlo", "monospace"],
        display: ["var(--font-garamond)", "Garamond", "Georgia", "serif"],
      },
    },
  },
  plugins: [],
};

export default config;
