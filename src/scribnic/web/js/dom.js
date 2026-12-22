/** Small helpers to build the page. Text is only ever inserted as text. */

/**
 * Creates an element. Properties are set on the element, except `class` and those
 * with a dash or named `role` or `for`, which become attributes. Handlers go in
 * `onclick` and similar.
 * @param {string} tag
 * @param {object} properties
 * @param {...(Node | string | null | false)} children strings become text nodes
 */
export function h(tag, properties = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(properties)) {
    if (["class", "role", "for"].includes(name) || name.includes("-")) {
      element.setAttribute(name, value);
    } else {
      element[name] = value;
    }
  }
  element.append(...children.filter((child) => child || child === ""));
  return element;
}

/** Changes text only when it differs, so selections and live regions stay calm. */
export function setText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

/** Shows a message, or hides its element when there is none. */
export function setMessage(element, text) {
  setText(element, text || "");
  element.hidden = !text;
}

/**
 * Asks a question in a modal dialog. Escape chooses `null`.
 * @param {{title: string, text: string[], choices: object[]}} question each choice
 *   has `value`, `label`, and optionally `danger`; the last one is focused
 * @returns {Promise<string | null>}
 */
export function ask({ title, text, choices }) {
  return new Promise((resolve) => {
    const buttons = choices.map(({ value, label, danger }) =>
      h("button", {
        type: "button",
        class: danger ? "danger" : "secondary",
        onclick: () => dialog.close(value),
      }, label));
    const dialog = h(
      "dialog",
      { "aria-labelledby": "dialog-title" },
      h("h2", { id: "dialog-title" }, title),
      ...text.map((paragraph) => h("p", {}, paragraph)),
      h("div", { class: "buttons" }, ...buttons),
    );
    dialog.addEventListener("close", () => {
      dialog.remove();
      resolve(dialog.returnValue || null);
    });
    document.body.append(dialog);
    dialog.showModal();
    buttons.at(-1).focus();
  });
}
