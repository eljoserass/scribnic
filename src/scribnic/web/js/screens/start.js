/** Starts a consultation, or says why it cannot start now. */

import { h, setMessage } from "../components/dom.js";
import { errorText } from "../text/messages.js";
import { strings } from "../text/strings.js";

const text = strings.list;

// In these the box will be ready by itself in a moment.
const WAITING = new Set(["connecting", "loading"]);

export class StartScreen {
  focused = false;

  #session;
  #busyWith = "";
  #recorder = h("scribnic-recorder");
  #file = h("input", { type: "file", accept: ".wav,audio/wav", hidden: true });
  #upload = h("button", { type: "button", class: "plain" }, text.upload);
  #state = h("p", { class: "notice", role: "status" });
  #openOther = h("button", { type: "button", hidden: true }, text.waiting.openOther);
  #error = h("p", { class: "notice problem", role: "alert", hidden: true });

  constructor(session) {
    this.#session = session;
    this.#recorder.addEventListener("record", () =>
      this.#begin(text.starting, () => session.record()));
    this.#upload.onclick = () => this.#file.click();
    this.#file.onchange = () => {
      const [file] = this.#file.files;
      this.#file.value = "";
      if (file) this.#begin(text.uploading, () => session.upload(file));
    };
    this.#openOther.onclick = () =>
      this.#begin("", () => session.adopt(session.box.active));
    this.element = h(
      "main",
      { class: "start" },
      h("h1", { tabIndex: -1 }, text.start),
      this.#recorder,
      h("p", { class: "help" }, text.recordHelp),
      this.#state,
      this.#openOther,
      this.#error,
      this.#upload,
      this.#file,
    );
    this.update();
  }

  update() {
    const { box, client } = this.#session;
    const ready = client && box.state === "ready" && !this.#busyWith;
    const waiting = client && (this.#busyWith || WAITING.has(box.state));
    const mode = ready ? "ready" : waiting ? "waiting" : "blocked";
    this.#recorder.state = { mode };
    this.#upload.disabled = !ready;
    setMessage(this.#state, this.#busyWith || this.#waitingFor());
    this.#state.classList.toggle("problem", isProblem(box.state) && Boolean(client));
    this.#openOther.hidden = !this.#otherIsActive() || Boolean(this.#busyWith);
  }

  /** Says why a recording cannot start now; empty when it can. */
  #waitingFor() {
    const { box, client } = this.#session;
    if (!client || box.state === "connecting") return text.waiting.connecting;
    if (box.state === "loading") return text.waiting.loading;
    if (this.#otherIsActive()) return text.waiting.otherConsultation;
    if (box.state === "busy") return text.waiting.busy;
    if (box.state === "error") {
      return `${strings.header.states.error}. ${strings.errors.detail(box.detail)}`;
    }
    if (box.state === "unreachable") {
      return `${strings.errors.unreachable} ${text.waiting.retrying} ${text.waiting.offline}`;
    }
    if (box.state === "ready") return "";
    return `${errorText({ kind: box.state })} ${text.waiting.offline}`;
  }

  #otherIsActive() {
    const { active } = this.#session.box;
    return Boolean(active) && !this.#session.records.has(active);
  }

  /** Runs a request that yields a consultation and goes to it. */
  async #begin(message, request) {
    setMessage(this.#error, "");
    this.#busyWith = message;
    this.update();
    try {
      location.hash = `#/consultation/${encodeURIComponent(await request())}`;
    } catch (error) {
      setMessage(this.#error, errorText(error));
    } finally {
      this.#busyWith = "";
      this.update();
    }
  }
}

function isProblem(state) {
  return !["connecting", "loading", "ready", "busy"].includes(state);
}
