/** One consultation: recording, waiting for the note, editing, and signing. */

import { isTerminal, phaseOf, problemOf } from "../consultation.js";
import { ask, h, setMessage, setText } from "../dom.js";
import { clockTime, dayAndTime, duration, isToday } from "../format.js";
import { errorText } from "../messages.js";
import { noteActions } from "../note_actions.js";
import { strings } from "../strings.js";

// Some speech models need half a minute of audio before their first text.
const EXPECT_TEXT_AFTER_SECONDS = 45;
const NEAR_BOTTOM_PIXELS = 80;

export class ConsultationScreen {
  #session;
  #id;
  #phase = null;
  #title = h("h1", { tabIndex: -1 });
  #error = h("p", { class: "notice problem", role: "alert", hidden: true });
  #body = h("div", { class: "phase" });
  #transcript = new TranscriptView();
  #data;
  #updatePhase = () => {};

  constructor(session, id) {
    this.#session = session;
    this.#id = id;
    this.#data = new DataSection(session, id, (action) => this.#attempt(action));
    this.element = h(
      "main",
      { class: "consultation" },
      h("div", { class: "heading" },
        h("a", { href: "#/", class: "back" }, strings.consultation.back), this.#title),
      this.#error,
      this.#body,
      this.#data.element,
    );
    this.update();
  }

  /** @param {{otherTab?: string}} change where the change came from */
  update(change = {}) {
    const record = this.#session.records.get(this.#id);
    const phase = record ? phaseOf(record) : "missing";
    if (phase !== this.#phase) this.#enter(phase, record);
    this.element.dataset.phase = phase;
    this.#data.update(record);
    if (!record) return;
    const { startedAt } = record;
    const when = isToday(startedAt) ? clockTime(startedAt) : dayAndTime(startedAt);
    setText(this.#title, strings.consultation.title(when));
    this.#transcript.update(record, phase === "recording");
    this.#updatePhase(record, change.otherTab === this.#id);
  }

  /** Builds the contents for a phase; `#updatePhase` then keeps them current. */
  #enter(phase, record) {
    const hadFocus = this.#body.contains(document.activeElement);
    this.#phase = phase;
    this.#updatePhase = () => {};
    setMessage(this.#error, "");
    const build = {
      missing: () => [h("p", {}, strings.consultation.missing)],
      recording: () => this.#recording(),
      processing: () => this.#processing(),
      cancelled: () => [h("p", { class: "notice" }, strings.cancelled)],
      editing: () => this.#editing(record),
      signed: () => this.#signed(record),
    };
    this.#body.replaceChildren(...build[phase]());
    // The focused button is gone, and focus would fall back to the page's top.
    if (hadFocus) this.#title.focus();
  }

  #recording() {
    const text = strings.recording;
    const elapsed = h("span", { class: "elapsed", role: "timer", "aria-label": text.elapsed });
    const bar = h("span", { class: "bar" });
    const meter = h("span", {
      class: "meter",
      role: "meter",
      "aria-label": text.level,
      "aria-valuemin": "0",
      "aria-valuemax": "100",
    }, bar);
    const finish = h("button", { type: "button", class: "finish" }, text.finish);
    const cancel = this.#cancelButton(text.cancel);
    const lost = h("p", { class: "notice problem", role: "status", hidden: true });
    const silent = h("p", { class: "notice", role: "status", hidden: true }, text.noTextYet);
    let finishing = false;
    finish.onclick = async () => {
      finishing = true;
      this.update();
      const done = await this.#attempt(() => this.#session.finish(this.#id));
      if (!done) finishing = false;
      this.update();
    };
    this.#updatePhase = (record) => {
      const connected = this.#session.connectionOf(this.#id) === "live";
      const level = connected ? this.#session.inputLevelOf(this.#id) : 0;
      // Speech sits low in a linear scale; the root spreads it over the bar.
      const percent = Math.round(Math.sqrt(Math.min(1, Math.max(0, level))) * 100);
      bar.style.width = `${percent}%`;
      meter.setAttribute("aria-valuenow", percent);
      setText(elapsed, duration(record.audioSeconds));
      finish.disabled = !connected || finishing;
      cancel.disabled = !connected;
      setText(finish, finishing ? text.finishing : text.finish);
      setMessage(lost, this.#connectionProblem(record, `${text.lost} ${text.lostHelp}`));
      const wordless = record.transcript.trim() === "";
      silent.hidden = !wordless || record.audioSeconds < EXPECT_TEXT_AFTER_SECONDS;
    };
    const band = h(
      "section",
      { class: "band", "aria-label": text.label },
      h("strong", { class: "label" }, text.label),
      elapsed,
      h("span", { class: "level" }, h("span", {}, text.level), meter),
      h("span", { class: "buttons" }, finish, cancel),
    );
    return [band, lost, silent, this.#transcript.element];
  }

  #processing() {
    const text = strings.processing;
    const step = h("strong", { class: "step", role: "status" });
    const lost = h("p", { class: "notice problem", role: "status", hidden: true });
    const cancel = this.#cancelButton(text.cancel);
    this.#updatePhase = (record) => {
      const connected = this.#session.connectionOf(this.#id) === "live";
      setText(step, text[record.status] ?? record.status);
      setMessage(lost, this.#connectionProblem(record, text.lost));
      cancel.disabled = !connected;
    };
    const progress = h("section", { class: "progress" }, step,
      h("p", {}, text.help), cancel);
    return [progress, lost, this.#transcript.element];
  }

  #editing(record) {
    const text = strings.note;
    const area = h("textarea", {
      id: "note",
      value: record.noteText ?? "",
      placeholder: text.placeholder,
      spellcheck: true,
      "aria-describedby": "review",
    });
    const saved = h("p", { class: "help" });
    const button = h("button", { type: "button", class: "primary" }, text.sign);
    area.oninput = () => {
      button.disabled = area.value.trim() === "";
      this.#session.editNote(this.#id, area.value).catch(() => {});
    };
    button.onclick = () =>
      this.#attempt(() => this.#session.sign(this.#id, area.value));
    button.disabled = area.value.trim() === "";
    this.#updatePhase = ({ savedAt, noteText }, fromOtherTab) => {
      if (fromOtherTab && document.activeElement !== area) area.value = noteText ?? "";
      const when = savedAt ? text.saved(clockTime(savedAt)) : text.savedInitially;
      setText(saved, this.#session.storageFailed ? "" : when);
    };
    const problem = problemOf(record);
    const reopened = record.earlierSignatures.at(-1);
    const explained = ["note_failed", "failed"].includes(problem) && record.error;
    return [
      problem && h("div", { class: "notice problem", role: "status" },
        h("p", {}, strings.problems[problem]),
        explained && h("p", { class: "help" }, strings.errors.detail(record.error))),
      reopened && h("p", { class: "notice" }, text.reopened(dayAndTime(reopened.signedAt))),
      h(
        "div",
        { class: "sheets" },
        this.#transcript.element,
        h("section", { class: "note" },
          h("h2", {}, h("label", { for: "note" }, text.title)),
          record.generatedNote && h("p", { id: "review", class: "review" }, text.review),
          area,
          h("div", { class: "buttons" }, button, saved)),
      ),
    ].filter(Boolean);
  }

  #signed(record) {
    const text = strings.note;
    const { signature, startedAt } = record;
    const outcome = h("p", { class: "outcome", role: "status" });
    const buttons = noteActions.map(({ label, run }) => {
      const act = async () => {
        setText(outcome, "");
        try {
          setText(outcome, await run({ ...signature, startedAt }));
        } catch (error) {
          setText(outcome, error.message);
        }
      };
      return h("button", { type: "button", class: "primary", onclick: act }, label);
    });
    const reopen = () => this.#attempt(() => this.#session.reopen(this.#id));
    return [
      h(
        "div",
        { class: "sheets" },
        this.#transcript.element,
        h("section", { class: "note" },
          h("h2", {}, text.title),
          h("p", { class: "stamp" },
            h("strong", {}, text.signed(dayAndTime(signature.signedAt))), ` ${text.locked}`),
          h("div", { class: "buttons" }, ...buttons,
            h("button", { type: "button", class: "secondary", onclick: reopen }, text.reopen)),
          outcome,
          h("p", { class: "help" }, text.notSent),
          h("div", { class: "signed-text", tabIndex: 0 }, signature.text)),
      ),
    ];
  }

  #connectionProblem(record, whenLost) {
    if (this.#session.isElsewhere(record)) {
      return strings.recording.elsewhere(record.boxAddress);
    }
    return this.#session.connectionOf(this.#id) === "live" ? "" : whenLost;
  }

  #cancelButton(label) {
    const text = strings.cancelDialog;
    const cancel = async () => {
      const answer = await ask({
        title: text.title,
        text: [text.text],
        choices: [
          { value: "cancel", label: text.confirm, danger: true },
          { value: "", label: text.keep },
        ],
      });
      if (answer) await this.#attempt(() => this.#session.cancel(this.#id));
    };
    return h("button", { type: "button", class: "cancel", onclick: cancel }, label);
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

/** The transcript, one paragraph per line, scrolled to the newest text. */
class TranscriptView {
  #lines = h("div", { class: "lines", tabIndex: 0, role: "group",
    "aria-labelledby": "transcript-title" });
  #shown = null;

  element = h("section", { class: "transcript" },
    h("h2", { id: "transcript-title" }, strings.consultation.transcript), this.#lines);

  update({ transcript }, live) {
    const text = transcript.trim() || (live
      ? strings.recording.waitingForText
      : strings.consultation.noTranscript);
    if (text === this.#shown) return;
    this.#shown = text;
    this.#lines.classList.toggle("empty", transcript.trim() === "");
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

/** Says where the data is and deletes either copy. */
class DataSection {
  #session;
  #id;
  #attempt;
  #box = h("p");
  #deleteFromBox = h("button", { type: "button", class: "secondary" },
    strings.data.deleteFromBox);
  #deleteHere = h("button", { type: "button", class: "secondary" },
    strings.data.deleteFromBrowser);

  /** @param {(action: () => Promise<void>) => Promise<boolean>} attempt */
  constructor(session, id, attempt) {
    const text = strings.data;
    this.#session = session;
    this.#id = id;
    this.#attempt = attempt;
    this.#deleteFromBox.onclick = () => attempt(() => session.deleteFromBox(id));
    this.#deleteHere.onclick = () => this.#askToDelete();
    this.element = h(
      "section",
      { class: "data", "aria-labelledby": "data-title" },
      h("h2", { id: "data-title" }, text.title),
      h("div", {}, h("h3", {}, text.box), this.#box, this.#deleteFromBox),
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
    this.#deleteFromBox.hidden = !record.onBox || active;
    this.#deleteFromBox.disabled = !this.#session.client;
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
    const { onBox, status } = this.#session.records.get(this.#id);
    const both = onBox && isTerminal(status);
    const answer = await ask({
      title: text.dialogTitle,
      text: onBox ? [text.dialogText, text.dialogBoxCopy] : [text.dialogText],
      choices: [
        ...(both ? [{ value: "both", label: text.deleteBoth, danger: true }] : []),
        { value: "here", label: text.deleteHere, danger: true },
        { value: "", label: text.keep },
      ],
    });
    if (!answer) return;
    const deleted = await this.#attempt(async () => {
      if (answer === "both") await this.#session.deleteFromBox(this.#id);
      await this.#session.deleteHere(this.#id);
    });
    if (deleted) location.hash = "#/";
  }
}
