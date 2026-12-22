/** Consultations and settings in IndexedDB, shared by the tabs of this browser. */

const DATABASE = "scribnic";
const CONSULTATIONS = "consultations";
const SETTINGS = "settings";

/** Owns the database connection and the channel that keeps other tabs informed. */
export class Store {
  #database;
  #channel = new BroadcastChannel(DATABASE);

  constructor(database) {
    this.#database = database;
  }

  static async open() {
    const request = indexedDB.open(DATABASE, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore(CONSULTATIONS, { keyPath: "id" });
      request.result.createObjectStore(SETTINGS);
    };
    return new Store(await result(request));
  }

  /** Calls back with the identifier of a consultation another tab changed. */
  onOtherTab(callback) {
    this.#channel.onmessage = (message) => callback(message.data);
  }

  all() {
    const transaction = this.#database.transaction(CONSULTATIONS);
    return result(transaction.objectStore(CONSULTATIONS).getAll());
  }

  get(id) {
    const transaction = this.#database.transaction(CONSULTATIONS);
    return result(transaction.objectStore(CONSULTATIONS).get(id));
  }

  /**
   * Replaces a consultation with `change(current)` in one transaction, so edits
   * and box updates never overwrite each other. Nothing is saved if it throws.
   * @param {"relaxed" | "strict"} durability `strict` waits for the disk, so that
   *   the change survives a power cut
   * @returns {Promise<object>} the saved consultation
   */
  update(id, change, durability = "relaxed") {
    const options = { durability };
    const transaction = this.#database.transaction(CONSULTATIONS, "readwrite", options);
    const consultations = transaction.objectStore(CONSULTATIONS);
    const reading = consultations.get(id);
    return new Promise((resolve, reject) => {
      let saved;
      let failure = null;
      reading.onsuccess = () => {
        try {
          saved = change(reading.result);
          consultations.put(saved);
        } catch (error) {
          failure = error;
          transaction.abort();
        }
      };
      transaction.oncomplete = () => {
        this.#channel.postMessage(id);
        resolve(saved);
      };
      transaction.onabort = () => reject(failure ?? transaction.error);
    });
  }

  async remove(id) {
    const transaction = this.#database.transaction(CONSULTATIONS, "readwrite");
    await result(transaction.objectStore(CONSULTATIONS).delete(id));
    this.#channel.postMessage(id);
  }

  setting(name) {
    const transaction = this.#database.transaction(SETTINGS);
    return result(transaction.objectStore(SETTINGS).get(name));
  }

  async saveSetting(name, value) {
    const transaction = this.#database.transaction(SETTINGS, "readwrite");
    await result(transaction.objectStore(SETTINGS).put(value, name));
  }
}

function result(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}
