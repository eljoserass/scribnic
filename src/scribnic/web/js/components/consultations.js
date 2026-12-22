/** The consultations kept in this browser: today's, and the earlier ones folded. */

import { clockTime, dayAndTime, duration, isToday } from "../text/format.js";
import { strings } from "../text/strings.js";
import { Component } from "./component.js";
import { css } from "./controls.js";
import { h, setText } from "./dom.js";

const text = strings.list;

const styles = css(`
  :host { display: block; }

  h2, summary {
    padding: 0.5rem 0.75rem;
    color: var(--quiet);
    font-size: var(--small);
    font-weight: 600;
  }

  summary { cursor: pointer; border-radius: var(--corner-small); }

  .empty { padding: 0.25rem 0.75rem; color: var(--quiet); font-size: var(--small); }

  .rows { display: grid; gap: 0.125rem; margin: 0; padding: 0; list-style: none; }

  a {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 0.125rem 0.75rem;
    padding: 0.625rem 0.75rem;
    border-radius: var(--corner-small);
    text-decoration: none;
  }

  a:hover { background: var(--fill); }

  a[aria-current] { background: var(--sheet); box-shadow: var(--lift); }

  .time { font-weight: 600; font-variant-numeric: tabular-nums; }

  .state { color: var(--quiet); font-size: var(--small); }

  .state[data-state="done"] { color: var(--ink); font-weight: 600; }

  .state[data-state="recording"] { color: var(--live); font-weight: 600; }

  .words {
    overflow: hidden;
    color: var(--quiet);
    font-size: var(--small);
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  .length {
    color: var(--quiet);
    font-size: var(--small);
    font-variant-numeric: tabular-nums;
    text-align: right;
  }

  @media (forced-colors: active) {
    a[aria-current] { outline: 1px solid; }
  }
`);

/** Set `linkTo` once, then `records` and `current` whenever they change. */
export class Consultations extends Component {
  /** Gives the address that opens a consultation. @type {(id: string) => string} */
  linkTo = (id) => `#${id}`;

  #rows = new Map();
  #empty;
  #today;
  #earlier;
  #earlierTitle;
  #earlierSection;

  constructor() {
    const empty = h("p", { class: "empty" }, text.empty);
    const today = h("ul", { class: "rows" });
    const earlier = h("ul", { class: "rows" });
    const earlierTitle = h("summary");
    const earlierSection = h("details", {}, earlierTitle, earlier);
    super(styles, h("h2", {}, text.title), empty, today, earlierSection);
    this.#empty = empty;
    this.#today = today;
    this.#earlier = earlier;
    this.#earlierTitle = earlierTitle;
    this.#earlierSection = earlierSection;
  }

  /** @param {import("../core/consultation.js").LocalConsultation[]} records newest first */
  set records(records) {
    const today = records.filter(({ startedAt }) => isToday(startedAt));
    const earlier = records.filter(({ startedAt }) => !isToday(startedAt));
    this.#empty.hidden = today.length > 0;
    this.#fill(this.#today, today);
    this.#fill(this.#earlier, earlier);
    this.#earlierSection.hidden = earlier.length === 0;
    setText(this.#earlierTitle, text.earlier(earlier.length));
  }

  /** Marks the consultation on screen. @param {string | null} id */
  set current(id) {
    for (const [key, row] of this.#rows) {
      if (key === id) row.firstChild.setAttribute("aria-current", "page");
      else row.firstChild.removeAttribute("aria-current");
    }
  }

  /** Reuses the row of each consultation, so keyboard focus is not lost. */
  #fill(list, records) {
    const rows = records.map((record) => this.#row(record));
    const same = rows.length === list.children.length
      && rows.every((row, index) => row === list.children[index]);
    if (!same) list.replaceChildren(...rows);
  }

  #row(record) {
    let row = this.#rows.get(record.id);
    if (!row) {
      const parts = ["time", "state", "words", "length"];
      const cells = parts.map((name) => h("span", { class: name }));
      row = h("li", {}, h("a", { href: this.linkTo(record.id) }, ...cells));
      this.#rows.set(record.id, row);
    }
    const [time, state, words, length] = row.firstChild.children;
    const { startedAt } = record;
    const name = record.signature ? "signed" : record.status;
    setText(time, isToday(startedAt) ? clockTime(startedAt) : dayAndTime(startedAt));
    setText(state, text.states[name] ?? name);
    state.dataset.state = name;
    setText(words, firstWords(record.transcript) || text.noText);
    setText(length, record.audioSeconds ? duration(record.audioSeconds) : "");
    return row;
  }
}

function firstWords(transcript) {
  return transcript.slice(0, 160).replaceAll(/\s+/g, " ").trim();
}

customElements.define("scribnic-consultations", Consultations);
