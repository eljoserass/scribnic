/** Keeps a consultation up to date through lost connections. */

import { isTerminal } from "./consultation.js";

const TIMING = {
  retryMs: [500, 1000, 2000, 4000],
  // A cable pulled out leaves the stream open and silent, so silence is checked.
  silenceMs: 6000,
  checkMs: 2000,
};

/**
 * Follows a consultation until it ends, reconnecting as often as needed. A
 * reconnection needs no catching up: each event carries the whole consultation.
 *
 * @param {import("./box.js").BoxClient} client
 * @param {string} id
 * @param {object} options
 * @param {AbortSignal} options.signal stops following; the box is not affected
 * @param {(consultation: object) => void} options.onConsultation
 * @param {(state: "live" | "lost") => void} options.onConnection
 * @param {typeof TIMING} [options.timing] shorter waits for tests
 * @returns {Promise<"ended" | "stopped" | "not_found" | "unauthorized">}
 */
export async function follow(client, id, options) {
  const { signal, onConsultation, onConnection, timing = TIMING } = options;
  let failures = 0;
  while (!signal.aborted) {
    const stream = watchedStream(client, id, signal, timing);
    try {
      for await (const consultation of stream) {
        if (signal.aborted) return "stopped";
        failures = 0;
        onConnection("live");
        onConsultation(consultation);
        if (isTerminal(consultation.status)) return "ended";
      }
    } catch (error) {
      if (signal.aborted) return "stopped";
      if (["not_found", "unauthorized"].includes(error.kind)) return error.kind;
      if (!error.kind) throw error;
    }
    if (signal.aborted) return "stopped";
    onConnection("lost");
    const last = timing.retryMs.length - 1;
    await pause(timing.retryMs[Math.min(failures, last)], signal);
    failures += 1;
  }
  return "stopped";
}

/** Yields the event stream, cutting it when silent and the box does not answer. */
async function* watchedStream(client, id, signal, timing) {
  const cut = new AbortController();
  const stop = () => cut.abort();
  signal.addEventListener("abort", stop);
  let lastActivity = Date.now();
  const onActivity = () => {
    lastActivity = Date.now();
  };
  let checking = false;
  const timer = setInterval(async () => {
    if (checking || Date.now() - lastActivity < timing.silenceMs) return;
    checking = true;
    try {
      await client.status();
      onActivity();
    } catch {
      cut.abort();
    } finally {
      checking = false;
    }
  }, timing.checkMs);
  try {
    yield* client.consultations(id, { signal: cut.signal, onActivity });
  } finally {
    clearInterval(timer);
    signal.removeEventListener("abort", stop);
  }
}

function pause(milliseconds, signal) {
  return new Promise((resolve) => {
    const timer = setTimeout(resolve, milliseconds);
    signal.addEventListener("abort", () => {
      clearTimeout(timer);
      resolve();
    }, { once: true });
  });
}
