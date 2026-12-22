/**
 * The consultation as this browser keeps it, and every change it can go through.
 * Plain data and pure functions: no network, storage, or page.
 *
 * @typedef {object} Signature
 * @property {string} text the note exactly as signed
 * @property {string} signedAt ISO time from this computer's clock
 *
 * @typedef {object} LocalConsultation
 * @property {string} id identifier given by the box
 * @property {string} boxAddress box that made it
 * @property {boolean} onBox whether the box still has its copy
 * @property {string} startedAt ISO time from this computer's clock; the clock of
 *   a box without internet may be wrong
 * @property {string} status the box's status, or `lost` if the box forgot it early
 * @property {number} audioSeconds
 * @property {string} transcript
 * @property {string | null} generatedNote the model's note, never edited
 * @property {string | null} noteText the note being edited
 * @property {string | null} error the box's explanation of a failure
 * @property {string | null} savedAt last edit by the clinician
 * @property {Signature | null} signature present while the note is locked
 * @property {(Signature & {reopenedAt: string})[]} earlierSignatures
 */

const TERMINAL = new Set(["done", "error", "cancelled", "lost"]);

export function isTerminal(status) {
  return TERMINAL.has(status);
}

/** Starts the local copy of a consultation the box has just described. */
export function fromBox(remote, boxAddress, now) {
  const empty = {
    id: remote.id,
    startedAt: now,
    generatedNote: null,
    noteText: null,
    savedAt: null,
    signature: null,
    earlierSignatures: [],
  };
  return applyRemote(empty, remote, boxAddress);
}

/**
 * Brings in the box's latest snapshot. It never touches what the clinician wrote
 * or signed: the model's note only fills a note that nobody has started.
 */
export function applyRemote(record, remote, boxAddress) {
  const generatedNote = remote.note ?? record.generatedNote;
  return {
    ...record,
    boxAddress,
    onBox: true,
    status: remote.status,
    audioSeconds: remote.audio_seconds ?? 0,
    transcript: remote.transcript ?? "",
    generatedNote,
    noteText: record.noteText ?? generatedNote,
    error: remote.error?.message ?? remote.error ?? null,
  };
}

/** Records that the box no longer has it; one still running can never finish. */
export function forgottenByBox(record) {
  const status = isTerminal(record.status) ? record.status : "lost";
  return { ...record, onBox: false, status };
}

export function editNote(record, text, now) {
  if (record.signature) throw new Error("A signed note is locked.");
  return { ...record, noteText: text, savedAt: now };
}

export function sign(record, text, now) {
  if (record.signature) throw new Error("The note is already signed.");
  if (text.trim() === "") throw new Error("An empty note cannot be signed.");
  const edited = editNote(record, text, now);
  return { ...edited, signature: { text, signedAt: now } };
}

/** Unlocks the note and keeps the earlier signed text. */
export function reopen(record, now) {
  if (!record.signature) throw new Error("The note is not signed.");
  const earlier = { ...record.signature, reopenedAt: now };
  return {
    ...record,
    signature: null,
    earlierSignatures: [...record.earlierSignatures, earlier],
  };
}

/** Which of the consultation's screens applies. */
export function phaseOf(record) {
  if (record.signature) return "signed";
  if (record.status === "recording") return "recording";
  if (!isTerminal(record.status)) return "processing";
  return record.status === "cancelled" ? "cancelled" : "editing";
}

/** What the clinician must know before trusting the result, if anything. */
export function problemOf(record) {
  if (record.status === "lost") return "lost";
  const silent = record.transcript.trim() === "";
  if (record.status === "error") return silent ? "failed" : "note_failed";
  if (record.status !== "done") return null;
  if (silent) return "empty_transcript";
  return record.generatedNote?.trim() ? null : "empty_note";
}
