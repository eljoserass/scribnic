/** The web page: navigation, and where each component goes. */

import "./components/box_state.js";
import "./components/consultations.js";
import "./components/note.js";
import "./components/recorder.js";
import "./components/transcript.js";
import { controls } from "./components/controls.js";
import { h, setMessage, setText } from "./components/dom.js";
import { Session } from "./core/session.js";
import { ConnectScreen } from "./screens/connect.js";
import { ConsultationScreen } from "./screens/consultation.js";
import { StartScreen } from "./screens/start.js";
import { duration } from "./text/format.js";
import { language, strings } from "./text/strings.js";

const CONSULTATION_ROUTE = "#/consultation/";

class App {
  #session;
  #root;
  #screen = null;
  #resumed = false;
  #boxState = h("scribnic-box-state");
  #list = h("scribnic-consultations", { linkTo: consultationRoute });
  #reminderTime = h("span", { class: "elapsed" });
  #reminderLink = h("a", {}, strings.recording.returnToIt);
  #reminder = h("div", { class: "reminder", hidden: true },
    h("strong", {}, strings.recording.label), this.#reminderTime, this.#reminderLink);
  #storageError = h("p", { class: "notice problem", role: "alert", hidden: true });
  #screenSlot = h("div", { class: "screen" });

  constructor(session, root) {
    this.#session = session;
    this.#root = root;
    root.className = "app";
    root.replaceChildren(
      h("header", { class: "brand" },
        h("a", { href: "#/", class: "name" },
          h("img", { src: "icon.svg", alt: "" }), strings.pageTitle),
        h("a", { href: "#/", class: "new" }, strings.list.start)),
      h("div", { class: "box" }, this.#boxState,
        h("a", { href: "#/connection" }, strings.header.change)),
      h("div", { class: "outlet" }, this.#reminder, this.#storageError, this.#screenSlot),
      h("nav", { class: "list", "aria-label": strings.list.title }, this.#list),
    );
    session.addEventListener("change", () => this.#update());
    addEventListener("hashchange", () => this.#navigate());
    addEventListener("beforeunload", (event) => {
      if (session.storageFailed) event.preventDefault();
    });
    if (!session.client) location.replace("#/connection");
    this.#navigate();
  }

  #navigate() {
    const id = shownConsultation();
    if (id) {
      this.#screen = new ConsultationScreen(this.#session, id);
    } else if (location.hash === "#/connection") {
      this.#screen = new ConnectScreen(this.#session);
    } else {
      this.#screen = new StartScreen(this.#session);
    }
    this.#root.classList.toggle("home", this.#screen instanceof StartScreen);
    this.#screenSlot.replaceChildren(this.#screen.element);
    scrollTo(0, 0);
    this.#screenSlot.parentElement.scrollTop = 0;
    this.#screen.element.querySelector("h1").focus();
    this.#update();
  }

  #update() {
    const { client, box, consultations, recording, storageFailed } = this.#session;
    this.#boxState.state = client ? box.state : "";
    this.#list.records = consultations;
    this.#list.current = shownConsultation();
    setMessage(this.#storageError, storageFailed ? strings.errors.storage : "");
    this.#showRecording(recording);
    this.#screen.update();
    this.#root.classList.toggle("focused", this.#screen.focused);
    this.#resume();
  }

  /** Makes a recording in progress visible on every screen and in the tab. */
  #showRecording(recording) {
    this.#root.classList.toggle("recording", Boolean(recording));
    const time = recording ? duration(recording.audioSeconds) : "";
    document.title = recording ? strings.recordingTitle(time) : strings.pageTitle;
    this.#reminder.hidden = !recording || recording.id === shownConsultation();
    setText(this.#reminderTime, time);
    if (recording) this.#reminderLink.href = consultationRoute(recording.id);
  }

  /** After a reload on the start, returns once to a consultation still running. */
  #resume() {
    const { box, records } = this.#session;
    if (this.#resumed || ["connecting", "unreachable"].includes(box.state)) return;
    this.#resumed = true;
    const onStart = ["", "#", "#/"].includes(location.hash);
    if (onStart && records.has(box.active)) location.hash = consultationRoute(box.active);
  }
}

function consultationRoute(id) {
  return CONSULTATION_ROUTE + encodeURIComponent(id);
}

/** @returns {string | null} the consultation that the address names */
function shownConsultation() {
  const { hash } = location;
  if (!hash.startsWith(CONSULTATION_ROUTE)) return null;
  return decodeURIComponent(hash.slice(CONSULTATION_ROUTE.length));
}

document.documentElement.lang = language;
document.adoptedStyleSheets = [controls];
const root = document.getElementById("app");
try {
  new App(await Session.open(), root);
} catch (error) {
  console.error(error);
  root.replaceChildren(h("p", { class: "boot", role: "alert" }, strings.errors.noStorage));
}
