/** Explains failures to the clinician. */

import { strings } from "./strings.js";

// For these the box's own words say more than the general text.
const EXPLAINED_BY_BOX = new Set(["invalid_input", "not_ready"]);

/** Returns what went wrong and, when it helps, the box's own words. */
export function errorText(error) {
  const known = strings.errors[error.kind];
  const text = typeof known === "string" ? known : strings.errors.other;
  const explained = !known || EXPLAINED_BY_BOX.has(error.kind);
  if (!explained || !error.detail) return text;
  return `${text} ${strings.errors.detail(error.detail)}`;
}
