/** Starts consultations and lists the ones in this browser. */

import { h, setMessage, setText } from "../dom.js";
import { clockTime, dayAndTime, duration, isToday } from "../format.js";
import { errorText } from "../messages.js";
import { strings } from "../strings.js";

const text = strings.list;

export class ListScreen {
  #session;
  #busyWith = "";
  #rows = new Map();
  #record = h("button", { type: "button", class: "primary record" }, text.record);
  #file = h("input", { type: "file", accept: ".wav,audio/wav", hidden: true });
  #upload = h("button", { type: "button", class: "secondary" }, text.upload);
  #state = h("p", { class: "notice", role: "status" });
  #openOther = h("button", { type: "button", class: "secondary", hidden: true },
    text.waiting.openOther);
  #error = h("p", { class: "notice problem", role: "alert", hidden: true });
  #empty = h("p", { class: "empty" }, text.empty);
  #today = h("ul", { class: "rows" });
  #earlier = h("ul", { class: "rows" });
  #earlierTitle = h("summary");
  #earlierSection = h("details", {}, this.#earlierTitle, this.#earlier);

  constructor(session) {
    this.#session = session;
    this.#record.onclick = () => this.#begin(text.starting, () => session.record());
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
      { class: "list" },
      h("div", { class: "start" }, this.#record, this.#upload, this.#file,
        h("p", { class: "help" }, text.recordHelp)),
      this.#state,
      this.#openOther,
      this.#error,
      h("h1", { tabIndex: -1 }, text.title),
      this.#empty,
      this.#today,
      this.#earlierSection,
    );
    this.update();
  }

  update() {
    const { box, client, consultations } = this.#session;
    const ready = client && box.state === "ready" && !this.#busyWith;
    this.#record.disabled = !ready;
    this.#upload.disabled = !ready;
    setMessage(this.#state, this.#busyWith || this.#waitingFor());
    this.#state.classList.toggle("problem", isProblem(box.state) && Boolean(client));
    this.#openOther.hidden = !this.#otherIsActive() || Boolean(this.#busyWith);

    const today = consultations.filter(({ startedAt }) => isToday(startedAt));
    const earlier = consultations.filter(({ startedAt }) => !isToday(startedAt));
    this.#empty.hidden = today.length > 0;
    this.#fill(this.#today, today);
    this.#fill(this.#earlier, earlier);
    this.#earlierSection.hidden = earlier.length === 0;
    setText(this.#earlierTitle, text.earlier(earlier.length));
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

  /** Reuses the row of each consultation, so keyboard focus is not lost. */
  #fill(list, consultations) {
    const rows = consultations.map((record) => this.#row(record));
    const same = rows.length === list.children.length
      && rows.every((row, index) => row === list.children[index]);
    if (!same) list.replaceChildren(...rows);
  }

  #row(record) {
    let row = this.#rows.get(record.id);
    if (!row) {
      const parts = ["time", "words", "length", "state"];
      const cells = parts.map((name) => h("span", { class: name }));
      const href = `#/consultation/${encodeURIComponent(record.id)}`;
      row = h("li", {}, h("a", { href }, ...cells));
      this.#rows.set(record.id, row);
    }
    const [time, words, length, state] = row.firstChild.children;
    const { startedAt } = record;
    const name = record.signature ? "signed" : record.status;
    setText(time, isToday(startedAt) ? clockTime(startedAt) : dayAndTime(startedAt));
    setText(words, firstWords(record.transcript) || text.noText);
    setText(length, record.audioSeconds ? duration(record.audioSeconds) : "");
    setText(state, text.states[name] ?? name);
    state.dataset.state = name;
    return row;
  }
}

function isProblem(state) {
  return !["connecting", "loading", "ready", "busy"].includes(state);
}

function firstWords(transcript) {
  return transcript.slice(0, 160).replaceAll(/\s+/g, " ").trim();
}
