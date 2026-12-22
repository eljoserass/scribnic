/** Client for the HTTP API of the AI box. */

import { readEvents } from "./sse.js";

const REQUEST_TIMEOUT_MS = 8000;
// Opening a microphone can be slow, and giving up would leave it recording unseen.
const RECORD_TIMEOUT_MS = 30_000;

/**
 * A failed request. `kind` is `unreachable`, `not_a_box`, or an error code of the
 * API such as `unauthorized` or `busy`; `detail` is the box's own explanation.
 */
export class BoxError extends Error {
  constructor(kind, detail = "") {
    super(detail || kind);
    this.kind = kind;
    this.detail = detail;
  }
}

/**
 * Completes what a person types as an address: "192.168.1.20:8000" is enough.
 * @returns {string | null} the origin, or null if it cannot be an address
 */
export function normalizeAddress(typed) {
  const text = typed.trim();
  if (text === "") return null;
  const hasScheme = /^[a-z][a-z0-9+.-]*:\/\//i.test(text);
  try {
    const url = new URL(hasScheme ? text : `http://${text}`);
    return ["http:", "https:"].includes(url.protocol) ? url.origin : null;
  } catch {
    return null;
  }
}

export class BoxClient {
  /**
   * @param {string} address origin of the box
   * @param {string} code access code, sent only to that origin
   */
  constructor(address, code) {
    this.address = address;
    this.code = code;
  }

  status() {
    return this.#json("GET", "/v1/status");
  }

  record() {
    const options = {
      body: JSON.stringify({ source: "microphone" }),
      type: "application/json",
      timeout: RECORD_TIMEOUT_MS,
    };
    return this.#json("POST", "/v1/consultations", options);
  }

  /** Sends an existing recording. It has no time limit: files can be large. */
  upload(file) {
    const options = { body: file, type: "audio/wav", timeout: null };
    return this.#json("POST", "/v1/consultations", options);
  }

  finish(id) {
    return this.#request("POST", `${consultationPath(id)}/finish`);
  }

  cancel(id) {
    return this.#request("POST", `${consultationPath(id)}/cancel`);
  }

  delete(id) {
    return this.#request("DELETE", consultationPath(id));
  }

  get(id) {
    return this.#json("GET", consultationPath(id));
  }

  /** Yields the consultation each time it changes, until the box ends the stream. */
  async *consultations(id, { signal, onActivity }) {
    const path = `${consultationPath(id)}/events`;
    const response = await this.#request("GET", path, { signal });
    try {
      for await (const { event, data } of readEvents(response.body, onActivity)) {
        if (event === "consultation") yield JSON.parse(data);
      }
    } catch (error) {
      throw new BoxError("unreachable", String(error));
    }
  }

  async #json(method, path, options) {
    const response = await this.#request(method, path, options);
    try {
      return await response.json();
    } catch (error) {
      throw new BoxError("not_a_box", String(error));
    }
  }

  /** Sends one request and turns every failure into a BoxError. */
  async #request(method, path, options = {}) {
    const { body, type, signal, timeout = REQUEST_TIMEOUT_MS } = options;
    const headers = { Authorization: `Bearer ${this.code}` };
    if (type) headers["Content-Type"] = type;
    const limit = timeout ? AbortSignal.timeout(timeout) : undefined;
    let response;
    try {
      response = await fetch(this.address + path, {
        method,
        headers,
        body,
        signal: signal ?? limit,
        cache: "no-store",
        credentials: "omit",
        redirect: "error",
      });
    } catch (error) {
      throw new BoxError("unreachable", String(error));
    }
    if (!response.ok) throw await readError(response);
    return response;
  }
}

function consultationPath(id) {
  return `/v1/consultations/${encodeURIComponent(id)}`;
}

/** Reads the API's error body. Without one, whatever answered is not a box. */
async function readError(response) {
  try {
    const { error } = await response.json();
    return new BoxError(String(error.code), String(error.message ?? ""));
  } catch {
    const kind = response.status === 401 ? "unauthorized" : "not_a_box";
    return new BoxError(kind, `HTTP ${response.status}`);
  }
}
