/** One line that says whether the box can be used. */

import { strings } from "../text/strings.js";
import { Component } from "./component.js";
import { css } from "./controls.js";
import { h, setText } from "./dom.js";

const styles = css(`
  :host { display: inline-block; font-size: var(--small); }

  span::before {
    content: "";
    display: inline-block;
    width: 0.6em;
    height: 0.6em;
    margin-right: 0.5em;
    border: 2px solid var(--quiet);
    border-radius: 50%;
  }

  [data-state="busy"]::before { background: var(--quiet); }

  [data-state="ready"]::before { border-color: var(--ready); background: var(--ready); }
`);

/** Set `state` to the box's state, or to an empty text when there is no box. */
export class BoxState extends Component {
  #text;

  constructor() {
    const text = h("span", { role: "status" });
    super(styles, text);
    this.#text = text;
  }

  set state(state) {
    this.hidden = !state;
    this.#text.dataset.state = state;
    setText(this.#text, state ? (strings.header.states[state] ?? state) : "");
  }
}

customElements.define("scribnic-box-state", BoxState);
