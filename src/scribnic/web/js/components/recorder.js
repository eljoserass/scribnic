/** The light of the box: starts a recording and shows that it is listening. */

import { duration } from "../text/format.js";
import { strings } from "../text/strings.js";
import { Component } from "./component.js";
import { css } from "./controls.js";
import { h, setText } from "./dom.js";

const DOTS = 24;
const HALF = DOTS / 2;

const styles = css(`
  :host { display: grid; justify-items: center; gap: 1.25rem; }

  .light {
    position: relative;
    display: grid;
    place-items: center;
    width: 14rem;
    height: 14rem;
  }

  .ring { position: absolute; inset: 0; pointer-events: none; }

  .ring i {
    position: absolute;
    top: 50%;
    left: 50%;
    width: 0.5rem;
    height: 0.5rem;
    margin: -0.25rem;
    border-radius: 50%;
    background: var(--field-line);
    opacity: 0.35;
    transform: rotate(calc(var(--place) * 360deg / ${DOTS})) translateY(-6.6rem);
    transition: opacity 140ms, background-color 140ms;
  }

  .disc {
    display: grid;
    align-content: center;
    justify-items: center;
    gap: 0.35rem;
    width: 10.5rem;
    height: 10.5rem;
    border-radius: 50%;
  }

  button.disc { padding: 0; font-size: var(--large); }

  .disc svg { width: 2rem; height: 2rem; }

  div.disc { background: var(--sheet); box-shadow: var(--lift); }

  .elapsed {
    font-size: 2.25rem;
    font-weight: 600;
    line-height: 1;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
  }

  .label { color: var(--quiet); font-size: var(--small); font-weight: 600; }

  .step { font-size: var(--large); text-align: center; }

  .step::after { content: "…"; }

  .buttons { justify-content: center; }

  .finish { min-height: 3.25rem; padding-inline: 2rem; font-size: 1.125rem; }

  [data-mode="ready"]:has(button:hover) i { background: var(--live); opacity: 0.6; }

  [data-mode="recording"] i { background: var(--live-faint); opacity: 1; }

  [data-mode="recording"] i.lit { background: var(--live); }

  [data-mode="recording"] .label { color: var(--live); }

  [data-mode="waiting"] i, [data-mode="working"] i {
    animation: sweep 2.4s linear infinite;
    animation-delay: calc(var(--place) * 2.4s / ${DOTS} - 2.4s);
  }

  @keyframes sweep {
    0% { background: var(--ink); opacity: 1; }
    45%, 100% { background: var(--field-line); opacity: 0.35; }
  }

  @media (forced-colors: active) {
    .disc { border: 1px solid; }
    .ring i { background: GrayText; forced-color-adjust: none; }
    [data-mode="recording"] i.lit { background: Highlight; }
  }
`);

/**
 * Set `state` to draw it. Reports `record`, `finish`, and `cancel`.
 *
 * @typedef {object} RecorderState
 * @property {"ready" | "blocked" | "waiting" | "recording" | "working"} mode `blocked`
 *   cannot record now; `waiting` will be able to by itself; `working` is writing
 * @property {number} [seconds] audio recorded so far
 * @property {number} [level] loudness of the microphone, from 0 to 1
 * @property {boolean} [connected] whether finishing and cancelling can reach the box
 * @property {boolean} [finishing]
 * @property {string} [step] what is being done while `working`
 */
export class Recorder extends Component {
  #light;
  #dots;
  #ring;
  #record;
  #listening;
  #elapsed;
  #label;
  #step;
  #finish;
  #cancel;

  constructor() {
    const text = strings.recording;
    const button = (name, label, className) => h("button",
      { type: "button", class: className, onclick: () => this.report(name) }, label);
    const dots = Array.from({ length: DOTS }, (_, place) => {
      const dot = h("i");
      dot.style.setProperty("--place", place);
      return dot;
    });
    const ring = h("div", { class: "ring" }, ...dots);
    const record = button("record", microphone(), "primary disc");
    record.append(strings.list.record);
    const elapsed = h("span",
      { class: "elapsed", role: "timer", "aria-label": text.elapsed });
    const label = h("span", { class: "label" }, text.label);
    const listening = h("div", { class: "disc" }, elapsed, label);
    const light = h("div", { class: "light" }, ring, record, listening);
    const step = h("strong", { class: "step", role: "status" });
    const finish = button("finish", text.finish, "primary finish");
    const cancel = button("cancel", text.cancel, "plain");
    super(styles, light, step, h("div", { class: "buttons" }, finish, cancel));
    this.#light = light;
    this.#dots = dots;
    this.#ring = ring;
    this.#record = record;
    this.#listening = listening;
    this.#elapsed = elapsed;
    this.#label = label;
    this.#step = step;
    this.#finish = finish;
    this.#cancel = cancel;
    this.state = { mode: "blocked" };
  }

  /** @param {RecorderState} state */
  set state({ mode, seconds = 0, level = 0, connected, finishing, step = "" }) {
    const recording = mode === "recording";
    const started = recording || mode === "working";
    this.#light.dataset.mode = mode;
    this.#record.hidden = started;
    this.#record.disabled = mode !== "ready";
    this.#listening.hidden = !started;
    setText(this.#elapsed, duration(seconds));
    this.#label.hidden = !recording;
    this.#step.hidden = !step;
    setText(this.#step, step);
    this.#finish.hidden = !recording;
    this.#finish.disabled = !connected || Boolean(finishing);
    setText(this.#finish, finishing ? strings.recording.finishing : strings.recording.finish);
    this.#cancel.hidden = !started;
    this.#cancel.disabled = !connected;
    this.#showLevel(recording, level);
  }

  /** Lights the ring from the bottom up both sides, like a meter bent in two. */
  #showLevel(recording, level) {
    // Speech sits low in a linear scale; the root spreads it over the ring.
    const height = recording ? Math.sqrt(Math.min(1, Math.max(0, level))) : 0;
    this.#dots.forEach((dot, place) => {
      const fromBottom = Math.abs(place - HALF) / HALF;
      dot.classList.toggle("lit", recording && fromBottom <= height);
    });
    const meter = {
      role: "meter",
      "aria-label": strings.recording.level,
      "aria-valuemin": "0",
      "aria-valuemax": "100",
      "aria-valuenow": Math.round(height * 100),
    };
    for (const [name, value] of Object.entries(meter)) {
      if (recording) this.#ring.setAttribute(name, value);
      else this.#ring.removeAttribute(name);
    }
  }
}

function microphone() {
  const draw = (tag, attributes, ...children) => {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    node.append(...children);
    return node;
  };
  return draw("svg", {
    viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.75",
    "stroke-linecap": "round", "aria-hidden": "true",
  }, draw("rect", { x: "9", y: "3", width: "6", height: "11", rx: "3" }),
  draw("path", { d: "M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3" }));
}

customElements.define("scribnic-recorder", Recorder);
