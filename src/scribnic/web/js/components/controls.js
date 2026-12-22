/** Buttons, links, and notices, the same inside components and around them. */

/** Builds a style sheet; the page's policy forbids `<style>` elements. */
export function css(text) {
  const sheet = new CSSStyleSheet();
  sheet.replaceSync(text);
  return sheet;
}

export const controls = css(`
  * { box-sizing: border-box; }

  [hidden] { display: none !important; }

  h1, h2, h3, p { margin: 0; }

  a { color: inherit; text-underline-offset: 0.2em; }

  :focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }

  button, input, textarea { font: inherit; color: inherit; }

  button {
    min-height: 2.75rem;
    padding: 0.5rem 1.25rem;
    border: 0;
    border-radius: var(--round);
    background: var(--fill);
    color: var(--ink);
    font-weight: 600;
    cursor: pointer;
    transition: background-color 120ms, opacity 120ms;
  }

  button:hover:not(:disabled) {
    background: color-mix(in srgb, var(--ink) 16%, var(--fill));
  }

  button.primary { background: var(--ink); color: var(--on-ink); }

  button.primary:hover:not(:disabled) {
    background: color-mix(in srgb, var(--ink) 84%, var(--ground));
  }

  button.plain { background: transparent; color: var(--quiet); }

  button.danger { background: transparent; color: var(--danger); }

  button:disabled {
    background: var(--fill);
    color: var(--quiet);
    cursor: not-allowed;
  }

  .buttons {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }

  .help { color: var(--quiet); font-size: var(--small); }

  .notice {
    padding: 0.75rem 1rem;
    border-radius: var(--corner-small);
    background: var(--fill);
  }

  .notice.problem { background: var(--problem); color: var(--on-problem); }

  .notice .help { color: inherit; }

  @media (prefers-reduced-motion: reduce) {
    *, ::before, ::after { animation: none !important; transition: none !important; }
  }

  /* Windows high contrast removes backgrounds, and buttons would lose their edge. */
  @media (forced-colors: active) {
    button, .notice { border: 1px solid; }
  }
`);
