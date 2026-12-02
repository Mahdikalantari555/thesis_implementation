/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/**/*.{html,js,svelte,ts}'],
  theme: {
    extend: {
      colors: {
        bg: '#070b10',
        panel: '#0d141c',
        panel2: '#111a24',
        border: '#1c2836',
        accent: '#35d0a5',
        accent2: '#22a583',
        txt: '#dbe6f0',
        dim: '#8296aa',
        warn: '#fbbf24',
        danger: '#fb7185'
      },
      fontFamily: {
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace']
      }
    }
  },
  plugins: []
};
