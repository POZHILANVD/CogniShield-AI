/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        cyber: {
          bg: "#070c1a",
          panel: "#0f172a",
          card: "#111c38",
          border: "#23335e",
          accent: "#38bdf8"
        }
      }
    }
  },
  plugins: []
};

