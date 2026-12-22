/** What was said, one paragraph per line, scrolled to the newest text. */

import { strings } from "../text/strings.js";
import { Component } from "./component.js";
import { css } from "./controls.js";
import { h, setText } from "./dom.js";

const NEAR_BOTTOM_PIXELS = 80;

const styles = css(`
  :host { display: flex; flex-direction: column; gap: 0.75rem; min-width: 0; }

  h2 { color: var(--quiet); font-size: var(--small); font-weight: 600; }

  .lines {
    flex: 1 1 auto;
    min-height: 0;
    overflow-y: auto;
    overflow-wrap: anywhere;
    padding-right: 0.5rem;
  }

  p { max-width: 44rem; }

  p + p { margin-top: 0.6em; }

  .empty p { color: var(--quiet); }

  :host([live]) .lines { font-size: var(--large); }

  :host([live]) p:not(:last-child) { color: var(--quiet); }
`);

/** Set `text` to draw it; the `live` attribute makes it follow the newest line. */
export class Transcript extends Component {
  #lines;
  #shown = null;

  constructor() {
    const lines = h("div", { class: "lines", tabIndex: 0, role: "group",
      "aria-labelledby": "title" });
    super(styles, h("h2", { id: "title" }, strings.consultation.transcript), lines);
    this.#lines = lines;
  }

  set text(transcript) {
    const live = this.hasAttribute("live");
    const spoken = transcript.trim();
    const text = spoken || (live
      ? strings.recording.waitingForText
      : strings.consultation.noTranscript);
    if (text === this.#shown) return;
    this.#shown = text;
    this.#lines.classList.toggle("empty", !spoken);
    const { scrollHeight, scrollTop, clientHeight } = this.#lines;
    const atBottom = scrollHeight - scrollTop - clientHeight < NEAR_BOTTOM_PIXELS;
    const lines = text.split("\n");
    while (this.#lines.children.length > lines.length) this.#lines.lastChild.remove();
    lines.forEach((line, index) => {
      const paragraph = this.#lines.children[index];
      if (paragraph) setText(paragraph, line);
      else this.#lines.append(h("p", {}, line));
    });
    // Do not pull the text away from someone reading further up.
    if (live && atBottom) this.#lines.scrollTop = this.#lines.scrollHeight;
  }
}

customElements.define("scribnic-transcript", Transcript);
