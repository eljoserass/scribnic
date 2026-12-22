/**
 * Server-sent events over fetch. EventSource cannot send an Authorization header.
 */

/** Turns decoded text, cut at any point, into complete events. */
export class SseParser {
  #line = "";
  #skipLineFeed = false;
  #event = "";
  #data = [];

  /**
   * Adds text and returns the events it completes.
   * @param {string} text
   * @returns {{event: string, data: string}[]}
   */
  push(text) {
    const events = [];
    let start = 0;
    for (let index = 0; index < text.length; index += 1) {
      const character = text[index];
      // A CRLF pair ends one line, even when the pair is split between chunks.
      if (this.#skipLineFeed && character === "\n") {
        this.#skipLineFeed = false;
        start = index + 1;
        continue;
      }
      this.#skipLineFeed = character === "\r";
      if (character === "\n" || character === "\r") {
        this.#line += text.slice(start, index);
        start = index + 1;
        this.#endLine(events);
      }
    }
    this.#line += text.slice(start);
    return events;
  }

  /** Interprets one line; a blank line completes the event. */
  #endLine(events) {
    const line = this.#line;
    this.#line = "";
    if (line === "") {
      if (this.#data.length > 0) {
        const data = this.#data.join("\n");
        events.push({ event: this.#event || "message", data });
      }
      this.#event = "";
      this.#data = [];
      return;
    }
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (field === "event") this.#event = value;
    if (field === "data") this.#data.push(value);
  }
}

/**
 * Yields the events of a response body. Every chunk, including keep-alive
 * comments, calls onActivity.
 * @param {ReadableStream<Uint8Array>} body
 * @param {() => void} onActivity
 */
export async function* readEvents(body, onActivity) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      onActivity();
      yield* parser.push(decoder.decode(value, { stream: true }));
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}
