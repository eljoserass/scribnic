/** The note as a sheet of paper: written and signed, or signed and locked. */

import { clockTime, dayAndTime } from "../text/format.js";
import { strings } from "../text/strings.js";
import { Component } from "./component.js";
import { css } from "./controls.js";
import { h, setText } from "./dom.js";

const styles = css(`
  :host { display: block; min-width: 0; }

  .sheet {
    display: flex;
    flex-direction: column;
    border-radius: var(--corner);
    background: var(--sheet);
    box-shadow: var(--lift);
  }

  .top { display: grid; gap: 0.25rem; padding: 1.5rem 1.75rem 0; }

  h2 { font-size: var(--large); letter-spacing: -0.01em; }

  textarea, .signed-text {
    width: 100%;
    min-height: max(16rem, 100dvh - 22rem);
    padding: 1rem 1.75rem 1.5rem;
    border: 0;
    background: transparent;
    line-height: 1.65;
  }

  textarea { display: block; resize: vertical; field-sizing: content; }

  /* The sheet is the field, so the sheet shows the focus. */
  textarea:focus-visible { outline: none; }

  .sheet:has(textarea:focus-visible) { outline: 2px solid var(--focus); }

  .signed-text { white-space: pre-wrap; overflow-wrap: anywhere; }

  .bar {
    position: sticky;
    bottom: 0;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem 1rem;
    padding: 0.875rem 1.75rem;
    border-top: 1px solid var(--line);
    border-radius: 0 0 var(--corner) var(--corner);
    background: var(--sheet);
  }

  .bar .outcome { font-weight: 600; }

  .bar .outcome:empty { display: none; }
`);

/**
 * Set `note` to draw it. Reports `edit` and `sign`, both with the text as detail,
 * and `reopen`.
 *
 * @typedef {object} NoteState
 * @property {string} text
 * @property {boolean} [fromModel] whether to warn that a model wrote it
 * @property {string | null} [savedAt] ISO time of the last edit
 * @property {boolean} [unsaved] the browser could not store it
 * @property {{text: string, signedAt: string} | null} [signature] locks the note
 */
export class Note extends Component {
  /**
   * What can be done with a signed note. Set it before the note.
   * @type {{label: string, run: () => Promise<string>}[]}
   */
  actions = [];

  #sheet;
  #area = null;
  #saved = null;
  #sign = null;
  #signedAt = null;

  constructor() {
    const sheet = h("section", { class: "sheet", "aria-labelledby": "title" });
    super(styles, sheet);
    this.#sheet = sheet;
  }

  /** @param {NoteState} note */
  set note(note) {
    const { text, savedAt, unsaved, signature } = note;
    if (signature) {
      if (this.#signedAt === signature.signedAt) return;
      this.#signedAt = signature.signedAt;
      this.#area = null;
      this.#drawSigned(signature);
      return;
    }
    if (!this.#area) this.#drawEditor(note);
    // The text also changes from another tab, but never under someone's cursor.
    if (this.shadowRoot.activeElement !== this.#area) this.#area.value = text;
    this.#sign.disabled = this.#area.value.trim() === "";
    const when = savedAt ? strings.note.saved(clockTime(savedAt)) : strings.note.savedInitially;
    setText(this.#saved, unsaved ? "" : when);
  }

  #drawEditor({ text, fromModel }) {
    const words = strings.note;
    this.#signedAt = null;
    this.#area = h("textarea", {
      id: "note",
      value: text,
      placeholder: words.placeholder,
      spellcheck: true,
      "aria-describedby": "review",
      oninput: () => {
        this.#sign.disabled = this.#area.value.trim() === "";
        this.report("edit", this.#area.value);
      },
    });
    this.#saved = h("p", { class: "help" });
    this.#sign = h("button", { type: "button", class: "primary",
      onclick: () => this.report("sign", this.#area.value) }, words.sign);
    this.#sheet.replaceChildren(
      h("div", { class: "top" },
        h("h2", { id: "title" }, h("label", { for: "note" }, words.title)),
        fromModel && h("p", { id: "review", class: "help" }, words.review)),
      this.#area,
      h("div", { class: "bar" }, this.#saved, this.#sign),
    );
  }

  #drawSigned({ text, signedAt }) {
    const words = strings.note;
    const outcome = h("p", { class: "outcome", role: "status" });
    const buttons = this.actions.map(({ label, run }, index) => {
      const act = async () => {
        setText(outcome, "");
        setText(outcome, await run().catch((error) => error.message));
      };
      const look = index === 0 ? "primary" : "secondary";
      return h("button", { type: "button", class: look, onclick: act }, label);
    });
    const reopen = h("button", { type: "button", class: "plain",
      onclick: () => this.report("reopen") }, words.reopen);
    this.#sheet.replaceChildren(
      h("div", { class: "top" },
        h("h2", { id: "title" }, words.title),
        h("p", { class: "help" },
          h("strong", {}, words.signed(dayAndTime(signedAt))), ` ${words.locked}`)),
      h("div", { class: "signed-text", tabIndex: 0 }, text),
      h("div", { class: "bar" },
        h("div", { class: "buttons" }, ...buttons, reopen),
        outcome,
        h("p", { class: "help" }, words.notSent)),
    );
  }
}

customElements.define("scribnic-note", Note);
