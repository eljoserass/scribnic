/** Asks for the box address and access code. */

import { BoxError, normalizeAddress } from "../core/box.js";
import { h, setMessage } from "../components/dom.js";
import { errorText } from "../text/messages.js";
import { strings } from "../text/strings.js";

const text = strings.connect;

export class ConnectScreen {
  focused = false;

  #session;
  #address;
  #code;
  #error = h("p", { class: "notice problem", role: "alert", hidden: true });
  #submit = h("button", { type: "submit", class: "primary" }, text.submit);

  constructor(session) {
    this.#session = session;
    const { client } = session;
    // The page usually comes from the box itself, so its origin is a good guess.
    const origin = location.protocol.startsWith("http") ? location.origin : "";
    this.#address = h("input", {
      id: "address",
      value: client?.address ?? origin,
      required: true,
      autocomplete: "off",
      autocapitalize: "none",
      spellcheck: false,
      inputMode: "url",
      "aria-describedby": "address-help",
    });
    this.#code = h("input", {
      id: "code",
      type: "password",
      value: client?.code ?? "",
      required: true,
      autocomplete: "off",
      "aria-describedby": "code-help",
    });
    this.element = this.#build(client, session.records.size > 0);
  }

  update() {}

  #build(client, hasConsultations) {
    const show = h("input", {
      type: "checkbox",
      onchange: () => {
        this.#code.type = show.checked ? "text" : "password";
      },
    });
    const form = h(
      "form",
      {
        onsubmit: (event) => {
          event.preventDefault();
          this.#connect();
        },
      },
      h("label", { for: "address" }, text.address),
      this.#address,
      h("p", { id: "address-help", class: "help" }, text.addressHelp),
      h("label", { for: "code" }, text.code),
      this.#code,
      h("p", { id: "code-help", class: "help" }, text.codeHelp),
      h("label", { class: "check" }, show, text.showCode),
      this.#error,
      h("div", { class: "buttons" }, this.#submit, client && this.#forgetButton()),
      h("p", { class: "help" }, text.remembered),
    );
    return h(
      "main",
      { class: "connect" },
      hasConsultations && h("a", { href: "#/", class: "back" }, text.back),
      h("h1", { tabIndex: -1 }, text.title),
      h("p", {}, text.intro),
      form,
    );
  }

  #forgetButton() {
    const forget = async () => {
      await this.#session.forgetBox();
      this.#code.value = "";
      this.#code.focus();
    };
    return h("button", { type: "button", class: "plain", onclick: forget }, text.forget);
  }

  async #connect() {
    const address = normalizeAddress(this.#address.value);
    if (!address) {
      setMessage(this.#error, text.invalidAddress);
      this.#address.focus();
      return;
    }
    this.#address.value = address;
    setMessage(this.#error, "");
    this.#busy(true);
    try {
      await this.#session.connect(address, this.#code.value.trim());
      location.hash = "#/";
    } catch (error) {
      this.#explain(error, address);
    } finally {
      this.#busy(false);
    }
  }

  #busy(busy) {
    this.#submit.disabled = busy;
    this.#submit.textContent = busy ? text.connecting : text.submit;
  }

  #explain(error, address) {
    if (!(error instanceof BoxError)) {
      console.error(error);
      setMessage(this.#error, strings.errors.storage);
      return;
    }
    // A box that rejects this page's origin looks just like one that is off.
    const refused = error.kind === "unreachable" && address !== location.origin;
    const hint = refused ? ` ${strings.errors.crossOrigin(location.origin)}` : "";
    setMessage(this.#error, errorText(error) + hint);
    if (error.kind === "unauthorized") this.#code.select();
  }
}
