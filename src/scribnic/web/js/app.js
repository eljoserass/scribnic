/** Starts the page: header, navigation between screens, and recording signals. */

import { h, setMessage, setText } from "./dom.js";
import { duration } from "./format.js";
import { ConnectScreen } from "./screens/connect.js";
import { ConsultationScreen } from "./screens/consultation.js";
import { ListScreen } from "./screens/list.js";
import { Session } from "./session.js";
import { language, strings } from "./strings.js";

const CONSULTATION_ROUTE = "#/consultation/";

class App {
  #session;
  #screen = null;
  #resumed = false;
  #boxState = h("span", { class: "box-state", role: "status" });
  #reminderTime = h("span", { class: "elapsed" });
  #reminderLink = h("a", {}, strings.recording.returnToIt);
  #reminder = h("div", { class: "reminder", hidden: true },
    h("strong", {}, strings.recording.label), this.#reminderTime, this.#reminderLink);
  #storageError = h("p", { class: "notice problem", role: "alert", hidden: true });
  #outlet = h("div", { class: "outlet" });

  constructor(session, root) {
    this.#session = session;
    const header = h(
      "header",
      {},
      h("a", { href: "#/", class: "brand" }, strings.pageTitle),
      this.#boxState,
      h("a", { href: "#/connection" }, strings.header.change),
    );
    root.replaceChildren(header, this.#reminder, this.#storageError, this.#outlet);
    session.addEventListener("change", (event) => this.#update(event.detail));
    addEventListener("hashchange", () => this.#navigate());
    addEventListener("beforeunload", (event) => {
      if (session.storageFailed) event.preventDefault();
    });
    if (!session.client) location.replace("#/connection");
    this.#navigate();
  }

  #navigate() {
    const { hash } = location;
    if (hash.startsWith(CONSULTATION_ROUTE)) {
      const id = decodeURIComponent(hash.slice(CONSULTATION_ROUTE.length));
      this.#screen = new ConsultationScreen(this.#session, id);
    } else if (hash === "#/connection") {
      this.#screen = new ConnectScreen(this.#session);
    } else {
      this.#screen = new ListScreen(this.#session);
    }
    this.#outlet.replaceChildren(this.#screen.element);
    scrollTo(0, 0);
    this.#screen.element.querySelector("h1").focus();
    this.#update();
  }

  #update(change) {
    const { client, box, recording, storageFailed } = this.#session;
    const { states } = strings.header;
    setText(this.#boxState, client ? (states[box.state] ?? box.state) : "");
    this.#boxState.dataset.state = client ? box.state : "";
    setMessage(this.#storageError, storageFailed ? strings.errors.storage : "");
    this.#showRecording(recording);
    this.#screen.update(change);
    this.#resume();
  }

  /** Makes a recording in progress visible on every screen and in the tab. */
  #showRecording(recording) {
    document.documentElement.classList.toggle("recording", Boolean(recording));
    const time = recording ? duration(recording.audioSeconds) : "";
    document.title = recording ? strings.recordingTitle(time) : strings.pageTitle;
    const route = recording && consultationRoute(recording.id);
    this.#reminder.hidden = !recording || location.hash === route;
    setText(this.#reminderTime, time);
    if (recording) this.#reminderLink.href = route;
  }

  /** After a reload on the list, returns once to a consultation still running. */
  #resume() {
    const { box, records } = this.#session;
    if (this.#resumed || ["connecting", "unreachable"].includes(box.state)) return;
    this.#resumed = true;
    const onList = ["", "#", "#/"].includes(location.hash);
    if (onList && records.has(box.active)) location.hash = consultationRoute(box.active);
  }
}

function consultationRoute(id) {
  return CONSULTATION_ROUTE + encodeURIComponent(id);
}

document.documentElement.lang = language;
const root = document.getElementById("app");
try {
  new App(await Session.open(), root);
} catch (error) {
  console.error(error);
  root.replaceChildren(h("p", { class: "boot", role: "alert" }, strings.errors.noStorage));
}
