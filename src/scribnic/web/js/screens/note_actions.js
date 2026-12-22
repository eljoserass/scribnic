/**
 * What can be done with a signed note. This is the place for an EHR adapter: add
 * an action here and the page shows its button. An action resolves to the sentence
 * shown to the clinician, or rejects with an Error carrying it.
 *
 * @typedef {{text: string, signedAt: string, startedAt: string}} SignedNote
 */

import { fileTime } from "../text/format.js";
import { strings } from "../text/strings.js";

/** @type {{label: string, run: (note: SignedNote) => Promise<string>}[]} */
export const noteActions = [
  { label: strings.actions.copy, run: copyNote },
  { label: strings.actions.download, run: downloadNote },
];

async function copyNote({ text }) {
  // The clipboard API exists only on https and localhost, not on http://<box-ip>.
  const copied = navigator.clipboard
    ? await navigator.clipboard.writeText(text).then(() => true, () => false)
    : false;
  if (copied || copyThroughSelection(text)) return strings.actions.copied;
  throw new Error(strings.actions.copyFailed);
}

/** Copies with the older command, which works on any page. */
function copyThroughSelection(text) {
  const focused = document.activeElement;
  const area = document.createElement("textarea");
  area.value = text;
  area.className = "offscreen";
  document.body.append(area);
  area.select();
  const copied = document.execCommand("copy");
  area.remove();
  focused?.focus();
  return copied;
}

async function downloadNote({ text, startedAt }) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = strings.actions.fileName(fileTime(startedAt));
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return strings.actions.downloaded;
}
