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
const UNSAVED_KEY = "scribnic.unsaved";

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
  #collecting = new Set();
  #poll = 0;
  #unsaved = new Map();

  /** Opens the stored consultations and resumes the remembered connection. */
  static async open() {
    const session = new Session();
    session.#store = await Store.open();
    await session.#recoverUnsaved();
    addEventListener("pagehide", () => session.#keepUnsaved());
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

  /** Whether it is running on a box this page is not connected to. */
  isElsewhere({ id, boxAddress }) {
    return !this.#follows.has(id) && boxAddress !== this.client?.address;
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

  async deleteHere(id) {
    this.#stopFollowing(id);
    this.#absent.add(id);
    await this.#store.remove(id);
    this.records.delete(id);
    this.#changed();
  }

  async editNote(id, text) {
    const edit = { text, at: now() };
    this.#unsaved.set(id, edit);
    await this.#change(id, (record) => editNote(record, edit.text, edit.at));
    if (this.#unsaved.get(id) === edit) this.#unsaved.delete(id);
  }

  sign(id, text) {
    return this.#change(id, (record) => sign(record, text, now()), "strict");
  }

  reopen(id) {
    return this.#change(id, (record) => reopen(record, now()), "strict");
  }

  /**
   * Leaves the last keystrokes where the next visit finds them. A closing page
   * abandons unfinished IndexedDB writes; localStorage writes at once.
   */
  #keepUnsaved() {
    if (this.#unsaved.size === 0) return;
    localStorage.setItem(UNSAVED_KEY, JSON.stringify([...this.#unsaved]));
  }

  async #recoverUnsaved() {
    const kept = JSON.parse(localStorage.getItem(UNSAVED_KEY) ?? "[]");
    for (const [id, { text, at }] of kept) {
      const recover = (record) =>
        record.signature || record.savedAt > at ? record : editNote(record, text, at);
      if (await this.#store.get(id)) await this.#store.update(id, recover);
    }
    localStorage.removeItem(UNSAVED_KEY);
  }

  /** Talks to another box, or to none, from now on. */
  #use(client) {
    for (const id of [...this.#follows.keys()]) this.#stopFollowing(id);
    this.#absent.clear();
    this.client = client;
    this.box = { state: "connecting", active: null, detail: "" };
    this.#restartPolling();
    this.#changed();
  }

  /** Asks for the status now, ignoring any answer still on its way. */
  #restartPolling() {
    this.#poll += 1;
    if (this.client) this.#pollStatus(this.#poll);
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
    this.#collect().catch((error) => this.#storageError(error));
  }

  /**
   * Takes finished consultations off the box, which is not where they are kept.
   * Only what reads back from this browser's storage is deleted there. Whatever
   * fails is tried again with the next status.
   */
  async #collect() {
    const { client } = this;
    for (const { id, onBox, boxAddress } of this.consultations) {
      if (!onBox || boxAddress !== client.address || this.#collecting.has(id)) continue;
      this.#collecting.add(id);
      try {
        const stored = await this.#store.get(id);
        if (!stored || !isTerminal(stored.status)) continue;
        await client.delete(id).catch((error) => {
          if (error.kind !== "not_found") throw error;
        });
        if (this.records.has(id)) await this.#change(id, forgottenByBox);
      } catch (error) {
        if (!error.kind) throw error;
      } finally {
        this.#collecting.delete(id);
      }
    }
  }

  #boxFailed(error) {
    this.box = { state: error.kind ?? "unreachable", active: null, detail: error.detail };
    this.#changed();
  }

  #begin(remote) {
    this.#absent.delete(remote.id);
    this.box = { state: "busy", active: remote.id, detail: "" };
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
    this.#restartPolling();
    this.#changed();
  }

  #stopFollowing(id) {
    this.#follows.get(id)?.stop.abort();
    this.#follows.delete(id);
  }

  async #notFound(id) {
    this.#absent.add(id);
    const sameBox = this.records.get(id)?.boxAddress === this.client?.address;
    if (!sameBox) return;
    // Another tab may have stored the end and taken it off the box: use its copy.
    const stored = await this.#store.get(id).catch(() => null);
    if (stored && isTerminal(stored.status)) this.records.set(id, stored);
    await this.#change(id, forgottenByBox).catch(() => {});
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
      // The box deletes its copy after the end, so that write waits for the disk.
      const durability = isTerminal(after.status) ? "strict" : "relaxed";
      this.#store
        .update(remote.id, merge, durability)
        .catch((error) => this.#storageError(error));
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
