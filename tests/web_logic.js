/**
 * Checks of the page's logic that need no box. test_web_browser.py runs them in a
 * browser, so the project needs no Node. Returns the failures as text.
 */

import { normalizeAddress } from "/js/core/box.js";
import * as consultation from "/js/core/consultation.js";
import { follow } from "/js/core/follow.js";
import { duration } from "/js/text/format.js";
import { SseParser } from "/js/core/sse.js";

const BOX = "http://box:8000";
const T1 = "2026-12-22T10:00:00.000Z";
const T2 = "2026-12-22T10:20:00.000Z";
const REMOTE = {
  id: "a", source: "microphone", status: "recording", created_at: T1,
  audio_seconds: 3, input_level: 0.2, transcript: "Hola", note: null, error: null,
};
const DONE = { ...REMOTE, status: "done", transcript: "Hola. Adiós.", note: "Nota" };

function equal(actual, expected) {
  const [left, right] = [JSON.stringify(actual), JSON.stringify(expected)];
  if (left !== right) throw new Error(`${left} is not ${right}`);
}

function throws(action) {
  try {
    action();
  } catch {
    return;
  }
  throw new Error("Nothing was thrown");
}

function finished(remote = DONE) {
  const started = consultation.fromBox(REMOTE, BOX, T1);
  return consultation.applyRemote(started, remote, BOX);
}

/** A client whose streams follow a script; the last step repeats. */
function scriptedClient(steps, status = async () => ({})) {
  const client = { opened: 0, status };
  client.consultations = async function* consultations(id, { signal }) {
    const step = steps[Math.min(client.opened, steps.length - 1)];
    client.opened += 1;
    yield* step(signal);
  };
  return client;
}

async function followed(client) {
  const seen = [];
  const outcome = await follow(client, "a", {
    signal: new AbortController().signal,
    onConsultation: ({ status }) => seen.push(status),
    onConnection: (state) => seen.push(state),
    timing: { retryMs: [1], silenceMs: 20, checkMs: 5 },
  });
  return [outcome, ...seen];
}

const checks = {
  "SSE events survive any split, with any line ending"() {
    const lines = [
      ": keep-alive", "event: consultation", 'data: {"a":', "data: 1}", "id: 9", "",
      "data:sin espacio ñ", "", "event: nothing", "", "data", "", "data: unfinished",
    ];
    const expected = [
      { event: "consultation", data: '{"a":\n1}' },
      { event: "message", data: "sin espacio ñ" },
      { event: "message", data: "" },
    ];
    for (const ending of ["\n", "\r\n", "\r"]) {
      const text = lines.join(ending);
      for (let size = 1; size <= text.length; size += 1) {
        const parser = new SseParser();
        const events = [];
        for (let start = 0; start < text.length; start += size) {
          events.push(...parser.push(text.slice(start, start + size)));
        }
        equal(events, expected);
      }
    }
  },
  "an address can be typed loosely"() {
    equal(normalizeAddress(" 192.168.1.20:8000 "), "http://192.168.1.20:8000");
    equal(normalizeAddress("https://box.local/some/path"), "https://box.local");
    equal(normalizeAddress("localhost:8000"), "http://localhost:8000");
    equal(normalizeAddress("javascript:alert(1)"), null);
    equal(normalizeAddress("ftp://box"), null);
    equal(normalizeAddress(""), null);
  },
  "durations"() {
    equal([0, 65.9, 3723].map(duration), ["00:00", "01:05", "1:02:03"]);
  },
  "a consultation goes through its phases"() {
    const phase = (status) => consultation.phaseOf(finished({ ...REMOTE, status }));
    equal(phase("recording"), "recording");
    equal(phase("transcribing"), "processing");
    equal(phase("writing_note"), "processing");
    equal(phase("done"), "editing");
    equal(phase("error"), "editing");
    equal(phase("cancelled"), "cancelled");
  },
  "a box snapshot never replaces what the clinician wrote or signed"() {
    const edited = consultation.editNote(finished(), "Mía", T2);
    const again = consultation.applyRemote(edited, { ...DONE, note: "Otra" }, BOX);
    equal(again.noteText, "Mía");
    const signed = consultation.sign(edited, "Firmada", T2);
    const later = consultation.applyRemote(signed, DONE, BOX);
    equal(later.signature, { text: "Firmada", signedAt: T2 });
    equal(later.noteText, "Firmada");
  },
  "a note emptied on purpose stays empty"() {
    const emptied = consultation.editNote(finished(), "", T2);
    equal(consultation.applyRemote(emptied, DONE, BOX).noteText, "");
  },
  "a signature locks the note until it is reopened"() {
    const signed = consultation.sign(finished(), "Nota", T1);
    throws(() => consultation.editNote(signed, "Otra", T2));
    throws(() => consultation.sign(signed, "Otra", T2));
    const reopened = consultation.reopen(signed, T2);
    equal(consultation.phaseOf(reopened), "editing");
    equal(reopened.earlierSignatures, [{ text: "Nota", signedAt: T1, reopenedAt: T2 }]);
    throws(() => consultation.reopen(reopened, T2));
    throws(() => consultation.sign(reopened, "  \n", T2));
  },
  "problems are told apart"() {
    const problem = (changes) =>
      consultation.problemOf(finished({ ...DONE, ...changes }));
    equal(problem({}), null);
    equal(problem({ status: "error", note: null }), "note_failed");
    equal(problem({ status: "error", note: null, transcript: "" }), "failed");
    equal(problem({ transcript: " " }), "empty_transcript");
    equal(problem({ note: "" }), "empty_note");
  },
  "a box that forgot a consultation leaves the local copy"() {
    const lost = consultation.forgottenByBox(consultation.fromBox(REMOTE, BOX, T1));
    equal([lost.status, lost.onBox, lost.transcript], ["lost", false, "Hola"]);
    equal(consultation.forgottenByBox(finished()).status, "done");
  },
  async "following reconnects until the consultation ends"() {
    const client = scriptedClient([
      async function* cut() { yield REMOTE; },
      async function* off() { throw Object.assign(new Error(), { kind: "unreachable" }); },
      async function* ends() { yield DONE; },
    ]);
    const expected = ["ended", "live", "recording", "lost", "lost", "live", "done"];
    equal(await followed(client), expected);
  },
  async "following stops when the box does not know the consultation"() {
    const client = scriptedClient([
      async function* gone() { throw Object.assign(new Error(), { kind: "not_found" }); },
    ]);
    equal(await followed(client), ["not_found"]);
  },
  async "a silent stream is cut when the box does not answer"() {
    const silent = async function* silent(signal) {
      yield REMOTE;
      await new Promise((resolve) => { signal.onabort = resolve; });
      throw Object.assign(new Error(), { kind: "unreachable" });
    };
    const ends = async function* ends() { yield DONE; };
    const dead = async () => { throw new Error("no answer"); };
    const client = scriptedClient([silent, ends], dead);
    const expected = ["ended", "live", "recording", "lost", "live", "done"];
    equal(await followed(client), expected);
  },
};

export async function run() {
  const failures = [];
  for (const [name, check] of Object.entries(checks)) {
    try {
      await check();
    } catch (error) {
      failures.push(`${name}: ${error.message}`);
    }
  }
  return { count: Object.keys(checks).length, failures };
}
