/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "Manrope", "system-ui", "-apple-system", "sans-serif"],
        display: ["Manrope", "Inter", "system-ui", "sans-serif"],
      },
      colors: {
        canvas: "#F8FAFC",
        paleblue: "#F0F7FF",
        surface: "#FFFFFF",
        royal: "#2563EB",
        tealaccent: "#0D9488",
        navy: "#0F172A",
        slatebody: "#475569",
        border: "#E2E8F0",
        success: "#16A34A",
        warning: "#D97706",
        danger: "#DC2626",
      },
    },
  },
  plugins: [],
};
