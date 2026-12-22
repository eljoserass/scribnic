/** One consultation: recording, waiting for the note, editing, and signing. */

import { ask, h, setMessage, setText } from "../components/dom.js";
import { isTerminal, phaseOf, problemOf } from "../core/consultation.js";
import { clockTime, dayAndTime, isToday } from "../text/format.js";
import { errorText } from "../text/messages.js";
import { strings } from "../text/strings.js";
import { noteActions } from "./note_actions.js";

// Some speech models need half a minute of audio before their first text.
const EXPECT_TEXT_AFTER_SECONDS = 45;

export class ConsultationScreen {
  #session;
  #id;
  #phase = null;
  #title = h("h1", { tabIndex: -1 });
  #error = h("p", { class: "notice problem", role: "alert", hidden: true });
  #body = h("div", { class: "phase" });
  #transcript = h("scribnic-transcript");
  #data;
  #updatePhase = () => {};

  constructor(session, id) {
    this.#session = session;
    this.#id = id;
    this.#data = new DataSection(session, id, (action) => this.#attempt(action));
    this.element = h(
      "main",
      { class: "consultation" },
      h("a", { href: "#/", class: "back" }, strings.consultation.back),
      this.#title,
      this.#error,
      this.#body,
      this.#data.element,
    );
    this.update();
  }

  /** Whether the screen is only for this consultation, with the others out of it. */
  get focused() {
    return ["recording", "processing"].includes(this.#phase);
  }

  update() {
    const record = this.#session.records.get(this.#id);
    const phase = record ? phaseOf(record) : "missing";
    if (phase !== this.#phase) this.#enter(phase, record);
    this.#data.update(record);
    if (!record) return;
    const { startedAt } = record;
    const when = isToday(startedAt) ? clockTime(startedAt) : dayAndTime(startedAt);
    setText(this.#title, strings.consultation.title(when));
    this.#transcript.text = record.transcript;
    this.#updatePhase(record);
  }

  /** Builds the contents for a phase; `#updatePhase` then keeps them current. */
  #enter(phase, record) {
    const hadFocus = this.#body.contains(document.activeElement);
    this.#phase = phase;
    this.#updatePhase = () => {};
    setMessage(this.#error, "");
    this.#transcript.toggleAttribute("live", ["recording", "processing"].includes(phase));
    const build = {
      missing: () => [h("p", {}, strings.consultation.missing)],
      recording: () => this.#recording(),
      processing: () => this.#processing(),
      cancelled: () => [h("p", { class: "notice" }, strings.cancelled)],
      editing: () => this.#editing(record),
      signed: () => this.#signed(),
    };
    this.#body.replaceChildren(...build[phase]());
    // The focused button is gone, and focus would fall back to the page's top.
    if (hadFocus) this.#title.focus();
  }

  #recording() {
    const text = strings.recording;
    const recorder = this.#recorder();
    const lost = h("p", { class: "notice problem", role: "status", hidden: true });
    const silent = h("p", { class: "notice", role: "status", hidden: true }, text.noTextYet);
    let finishing = false;
    recorder.addEventListener("finish", async () => {
      finishing = true;
      this.update();
      const done = await this.#attempt(() => this.#session.finish(this.#id));
      if (!done) finishing = false;
      this.update();
    });
    this.#updatePhase = (record) => {
      const connected = this.#connected();
      recorder.state = {
        mode: "recording",
        seconds: record.audioSeconds,
        level: connected ? this.#session.inputLevelOf(this.#id) : 0,
        connected,
        finishing,
      };
      setMessage(lost, this.#connectionProblem(record, `${text.lost} ${text.lostHelp}`));
      const wordless = record.transcript.trim() === "";
      silent.hidden = !wordless || record.audioSeconds < EXPECT_TEXT_AFTER_SECONDS;
    };
    return [lost, silent, h("div", { class: "running" }, recorder, this.#transcript)];
  }

  #processing() {
    const text = strings.processing;
    const recorder = this.#recorder();
    const lost = h("p", { class: "notice problem", role: "status", hidden: true });
    this.#updatePhase = (record) => {
      recorder.state = {
        mode: "working",
        seconds: record.audioSeconds,
        connected: this.#connected(),
        step: text[record.status] ?? record.status,
      };
      setMessage(lost, this.#connectionProblem(record, text.lost));
    };
    const side = h("div", { class: "side" }, recorder, h("p", { class: "help" }, text.help));
    return [lost, h("div", { class: "running" }, side, this.#transcript)];
  }

  #recorder() {
    const recorder = h("scribnic-recorder");
    recorder.addEventListener("cancel", () => this.#askToCancel());
    return recorder;
  }

  #editing(record) {
    const problem = problemOf(record);
    const reopened = record.earlierSignatures.at(-1);
    const explained = ["note_failed", "failed"].includes(problem) && record.error;
    return [
      problem && h("div", { class: "notice problem", role: "status" },
        h("p", {}, strings.problems[problem]),
        explained && h("p", { class: "help" }, strings.errors.detail(record.error))),
      reopened && h("p", { class: "notice" },
        strings.note.reopened(dayAndTime(reopened.signedAt))),
      this.#sheets(),
    ].filter(Boolean);
  }

  #signed() {
    return [this.#sheets()];
  }

  /** The note, editable until it is signed, beside what was said. */
  #sheets() {
    const note = h("scribnic-note");
    const { signature, startedAt } = this.#session.records.get(this.#id);
    note.actions = noteActions.map(({ label, run }) =>
      ({ label, run: () => run({ ...signature, startedAt }) }));
    // A failed write already shows on every screen, so there is nothing to add here.
    note.addEventListener("edit", ({ detail }) =>
      this.#session.editNote(this.#id, detail).catch(() => {}));
    note.addEventListener("sign", ({ detail }) =>
      this.#attempt(() => this.#session.sign(this.#id, detail)));
    note.addEventListener("reopen", () =>
      this.#attempt(() => this.#session.reopen(this.#id)));
    this.#updatePhase = (record) => {
      note.note = {
        text: record.noteText ?? "",
        fromModel: Boolean(record.generatedNote),
        savedAt: record.savedAt,
        unsaved: this.#session.storageFailed,
        signature: record.signature,
      };
    };
    return h("div", { class: "sheets" }, note, this.#transcript);
  }

  #connected() {
    return this.#session.connectionOf(this.#id) === "live";
  }

  #connectionProblem(record, whenLost) {
    if (this.#session.isElsewhere(record)) {
      return strings.recording.elsewhere(record.boxAddress);
    }
    return this.#connected() ? "" : whenLost;
  }

  async #askToCancel() {
    const text = strings.cancelDialog;
    const answer = await ask({
      title: text.title,
      text: [text.text],
      choices: [
        { value: "cancel", label: text.confirm, danger: true },
        { value: "", label: text.keep },
      ],
    });
    if (answer) await this.#attempt(() => this.#session.cancel(this.#id));
  }

  /** Runs an action and shows its failure. @returns whether it worked */
  async #attempt(action) {
    setMessage(this.#error, "");
    try {
      await action();
      return true;
    } catch (error) {
      if (!error.kind) console.error(error);
      setMessage(this.#error, error.kind ? errorText(error) : strings.errors.storage);
      return false;
    }
  }
}

/** Says where the data is and deletes this browser's copy. */
class DataSection {
  #session;
  #id;
  #attempt;
  #box = h("p");
  #deleteHere = h("button", { type: "button", class: "danger" },
    strings.data.deleteFromBrowser);

  /** @param {(action: () => Promise<void>) => Promise<boolean>} attempt */
  constructor(session, id, attempt) {
    const text = strings.data;
    this.#session = session;
    this.#id = id;
    this.#attempt = attempt;
    this.#deleteHere.onclick = () => this.#askToDelete();
    this.element = h(
      "section",
      { class: "data", "aria-labelledby": "data-title" },
      h("h2", { id: "data-title" }, text.title),
      h("div", {}, h("h3", {}, text.box), this.#box),
      h("div", {}, h("h3", {}, text.browser), h("p", {}, text.browserHas),
        this.#deleteHere),
    );
  }

  update(record) {
    const active = Boolean(record) && !isTerminal(record.status);
    // One left running on a box that is gone for good can still be deleted here.
    const stranded = active && this.#session.isElsewhere(record);
    this.element.hidden = !record || (active && !stranded);
    if (!record) return;
    setText(this.#box, this.#boxText(record, active));
  }

  #boxText({ onBox, boxAddress }, active) {
    const text = strings.data;
    if (!onBox) return text.boxEmpty;
    if (active) return text.boxActive;
    const here = boxAddress === this.#session.client?.address;
    return here ? text.boxHas : text.boxOther(boxAddress);
  }

  async #askToDelete() {
    const text = strings.data;
    const { onBox } = this.#session.records.get(this.#id);
    const answer = await ask({
      title: text.dialogTitle,
      text: onBox ? [text.dialogText, text.dialogBoxCopy] : [text.dialogText],
      choices: [
        { value: "here", label: text.deleteHere, danger: true },
        { value: "", label: text.keep },
      ],
    });
    if (!answer) return;
    const deleted = await this.#attempt(() => this.#session.deleteHere(this.#id));
    if (deleted) location.hash = "#/";
  }
}
