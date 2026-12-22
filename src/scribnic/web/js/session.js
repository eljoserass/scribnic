/** Everything the page knows and can do, independent of what is on screen. */

import { BoxClient } from "./box.js";
import {
  applyRemote,
  editNote,
  forgottenByBox,
  fromBox,
  isTerminal,
  reopen,
  sign,
} from "./consultation.js";
import { follow } from "./follow.js";
import { Store } from "./store.js";

const POLL_MS = 3000;

/**
 * Owns the store, the connection to one box, and the streams being followed. It
 * dispatches a `change` event after every change; `detail.otherTab` names the
 * consultation when the change came from another tab.
 */
export class Session extends EventTarget {
  /** @type {Map<string, import("./consultation.js").LocalConsultation>} */
  records = new Map();
  /** @type {BoxClient | null} */
  client = null;
  /** State of the box: the API's, `connecting`, or the kind of a BoxError. */
  box = { state: "connecting", active: null, detail: "" };
  storageFailed = false;

  #store;
  #follows = new Map();
  #absent = new Set();
  #poll = 0;

  /** Opens the stored consultations and resumes the remembered connection. */
  static async open() {
    const session = new Session();
    session.#store = await Store.open();
    session.#store.onOtherTab((id) => session.#reload(id));
    for (const record of await session.#store.all()) {
      session.records.set(record.id, record);
    }
    const remembered = await session.#store.setting("box");
    if (remembered) session.#use(new BoxClient(remembered.address, remembered.code));
    return session;
  }

  /** Newest first. */
  get consultations() {
    const byStart = (a, b) => b.startedAt.localeCompare(a.startedAt);
    return [...this.records.values()].sort(byStart);
  }

  get recording() {
    return this.consultations.find(({ status }) => status === "recording") ?? null;
  }

  /** How a consultation is being followed: `live`, `lost`, or `connecting`. */
  connectionOf(id) {
    return this.#follows.get(id)?.connection ?? "lost";
  }

  inputLevelOf(id) {
    return this.#follows.get(id)?.remote?.input_level ?? 0;
  }

  /**
   * Checks an address and code and remembers them if the box accepts them.
   * @throws {import("./box.js").BoxError}
   */
  async connect(address, code) {
    const client = new BoxClient(address, code);
    const status = await client.status();
    // Best effort: asks the browser not to discard notes when the disk is full.
    navigator.storage?.persist?.().catch(() => {});
    await this.#store.saveSetting("box", { address, code });
    this.#use(client);
    this.#applyStatus(status);
  }

  async forgetBox() {
    await this.#store.saveSetting("box", null);
    this.#use(null);
  }

  /** @returns {Promise<string>} identifier of the new consultation */
  async record() {
    return this.#begin(await this.client.record());
  }

  /** @returns {Promise<string>} identifier of the new consultation */
  async upload(file) {
    return this.#begin(await this.client.upload(file));
  }

  /** Follows a consultation of the box that this browser did not start. */
  async adopt(id) {
    return this.#begin(await this.client.get(id));
  }

  finish(id) {
    return this.#unlessChanged(this.client.finish(id));
  }

  cancel(id) {
    return this.#unlessChanged(this.client.cancel(id));
  }

  async deleteFromBox(id) {
    const elsewhere = this.records.get(id).boxAddress !== this.client.address;
    try {
      await this.client.delete(id);
    } catch (error) {
      // Not found is what we wanted, unless this is not the box that made it.
      if (error.kind !== "not_found" || elsewhere) throw error;
    }
    await this.#change(id, forgottenByBox);
  }

  async deleteHere(id) {
    this.#stopFollowing(id);
    this.#absent.add(id);
    await this.#store.remove(id);
    this.records.delete(id);
    this.#changed();
  }

  editNote(id, text) {
    return this.#change(id, (record) => editNote(record, text, now()));
  }

  sign(id, text) {
    return this.#change(id, (record) => sign(record, text, now()), "strict");
  }

  reopen(id) {
    return this.#change(id, (record) => reopen(record, now()), "strict");
  }

  /** Talks to another box, or to none, from now on. */
  #use(client) {
    for (const id of [...this.#follows.keys()]) this.#stopFollowing(id);
    this.#absent.clear();
    this.client = client;
    this.box = { state: "connecting", active: null, detail: "" };
    this.#poll += 1;
    if (client) this.#pollStatus(this.#poll);
    this.#changed();
  }

  /** Asks for the status every few seconds until another poll replaces it. */
  async #pollStatus(poll) {
    while (poll === this.#poll) {
      try {
        const status = await this.client.status();
        if (poll === this.#poll) this.#applyStatus(status);
      } catch (error) {
        if (poll === this.#poll) this.#boxFailed(error);
      }
      await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    }
  }

  #applyStatus({ state, active_consultation: active, error }) {
    this.box = { state, active, detail: error ?? "" };
    for (const { id, status } of this.records.values()) {
      const unfinished = !isTerminal(status) || id === active;
      if (unfinished && !this.#absent.has(id)) this.#follow(id);
    }
    this.#changed();
  }

  #boxFailed(error) {
    this.box = { state: error.kind ?? "unreachable", active: null, detail: error.detail };
    this.#changed();
  }

  #begin(remote) {
    this.#absent.delete(remote.id);
    this.#receive(remote);
    this.#follow(remote.id);
    return remote.id;
  }

  /** Ignores that the box had already moved on: its next event says where to. */
  async #unlessChanged(request) {
    try {
      await request;
    } catch (error) {
      if (error.kind !== "wrong_state") throw error;
    }
  }

  async #follow(id) {
    if (this.#follows.has(id)) return;
    const stop = new AbortController();
    const following = { stop, connection: "connecting", remote: null };
    this.#follows.set(id, following);
    const { client } = this;
    const outcome = await follow(client, id, {
      signal: stop.signal,
      onConsultation: (remote) => {
        following.remote = remote;
        this.#receive(remote);
      },
      onConnection: (connection) => {
        if (following.connection === connection) return;
        following.connection = connection;
        this.#changed();
      },
    });
    if (outcome === "stopped") return;
    this.#follows.delete(id);
    if (outcome === "not_found") await this.#notFound(id);
    if (outcome === "unauthorized") this.#boxFailed({ kind: outcome });
    this.#changed();
  }

  #stopFollowing(id) {
    this.#follows.get(id)?.stop.abort();
    this.#follows.delete(id);
  }

  async #notFound(id) {
    this.#absent.add(id);
    const sameBox = this.records.get(id)?.boxAddress === this.client?.address;
    if (sameBox) await this.#change(id, forgottenByBox).catch(() => {});
  }

  /** Shows a snapshot at once and stores it when more than the clock moved. */
  #receive(remote) {
    const { address } = this.client;
    const merge = (record) =>
      record ? applyRemote(record, remote, address) : fromBox(remote, address, now());
    const before = this.records.get(remote.id);
    const after = merge(before);
    this.records.set(remote.id, after);
    const stored = ["boxAddress", "status", "transcript", "noteText", "error"];
    if (!before || stored.some((name) => before[name] !== after[name])) {
      this.#store.update(remote.id, merge).catch((error) => this.#storageError(error));
    }
    this.#changed();
  }

  /** Applies a change in memory and in the store; rejects if it is not stored. */
  async #change(id, change, durability) {
    this.records.set(id, change(this.records.get(id)));
    this.#changed();
    try {
      await this.#store.update(id, change, durability);
      this.storageFailed = false;
    } catch (error) {
      this.#storageError(error);
      throw error;
    }
  }

  #storageError(error) {
    console.error(error);
    this.storageFailed = true;
    this.#changed();
  }

  async #reload(id) {
    const stored = await this.#store.get(id);
    const remote = this.#follows.get(id)?.remote;
    if (!stored) this.records.delete(id);
    else if (remote) this.records.set(id, applyRemote(stored, remote, stored.boxAddress));
    else this.records.set(id, stored);
    this.#changed({ otherTab: id });
  }

  #changed(detail = {}) {
    this.dispatchEvent(new CustomEvent("change", { detail }));
  }
}

function now() {
  return new Date().toISOString();
}
