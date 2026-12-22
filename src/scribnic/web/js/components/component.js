/**
 * What every component shares. A component draws what it is given and reports what
 * the clinician does with events. It knows nothing of the box, the storage, or the
 * page around it, so a browser extension or a desktop window can use it as it is.
 */

import { controls } from "./controls.js";

/** A custom element whose styles neither leak out nor are changed from outside. */
export class Component extends HTMLElement {
  /**
   * @param {CSSStyleSheet} styles
   * @param {...Node} children
   */
  constructor(styles, ...children) {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.adoptedStyleSheets = [controls, styles];
    root.append(...children);
  }

  /** Tells whoever placed the component that something happened. */
  report(name, detail) {
    this.dispatchEvent(new CustomEvent(name, { detail }));
  }
}
