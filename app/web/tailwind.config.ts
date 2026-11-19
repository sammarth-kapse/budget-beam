import type { Config } from "tailwindcss";

// Three text sizes only (sm 13, base 15, lg 22); colours are the CSS tokens in index.css.
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    fontSize: {
      sm: ["13px", { lineHeight: "18px" }],
      base: ["15px", { lineHeight: "22px" }],
      lg: ["22px", { lineHeight: "28px" }],
    },
    fontFamily: {
      sans: ['"IBM Plex Sans"', "system-ui", "sans-serif"],
      mono: ['"IBM Plex Mono"', "ui-monospace", "monospace"],
    },
    extend: {
      colors: {
        bg: "rgb(var(--bg) / <alpha-value>)",
        surface: "rgb(var(--surface) / <alpha-value>)",
        ink: "rgb(var(--ink) / <alpha-value>)",
        muted: "rgb(var(--muted) / <alpha-value>)",
        line: "rgb(var(--line) / <alpha-value>)",
        grid: "rgb(var(--grid) / <alpha-value>)",
        hover: "rgb(var(--hover) / <alpha-value>)",
        accent: "rgb(var(--accent) / <alpha-value>)",
        fixed: "rgb(var(--fixed) / <alpha-value>)",
        oneshot: "rgb(var(--one-shot) / <alpha-value>)",
        authors: "rgb(var(--authors) / <alpha-value>)",
      },
      borderRadius: { "2xl": "16px" },
      boxShadow: {
        card: "0 1px 2px rgba(26,26,26,0.04), 0 2px 8px rgba(26,26,26,0.03)",
        pop: "0 12px 32px rgba(26,26,26,0.12), 0 2px 6px rgba(26,26,26,0.06)",
      },
      screens: { wide: "1800px" },
    },
  },
  plugins: [],
} satisfies Config;
