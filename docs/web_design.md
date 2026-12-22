# How the clinician's page looks, and why

The page is used next to a patient, by someone who is not looking at it. So it asks
for one thing at a time, says little, and never makes the clinician wonder whether the
microphone is on.

It takes its calm from tools such as [Tandem](https://tandemhealth.ai): plenty of
white, black rounded buttons, the note as a sheet of paper. It does not copy their
colours or logo.

## Rules

1. **Coral means the box is listening.** It is used for nothing else. If there is
   coral on the screen, someone is being recorded.
2. **One black button per screen**: the next step. Everything else is grey or plain
   text.
3. **The ring is the box's light.** Its dots light up from the bottom with the voice,
   like the lights of a desk microphone. They turn while the box loads or writes, and
   rest when it is ready. It is the only decoration, and it always says something.
4. **While recording, the other consultations are hidden.** The patient may see the
   screen.
5. **The note is the only white sheet.** What was said stays beside it, without a
   background, to check the note against.
6. **Colour is never the only sign.** Every state is also written.

## Values

They are all in `src/scribnic/web/tokens.css`, for light and dark.

| Name | Use |
|---|---|
| `--ground`, `--sheet` | Background, and the note or a card on it |
| `--ink`, `--quiet` | Text, and secondary text |
| `--fill`, `--line` | Grey buttons and rows; separators |
| `--live`, `--live-faint` | Recording |
| `--ready`, `--problem`, `--danger` | The box can be used; a warning; deleting |

The type is the computer's own. A web font would be one more file to load from a box
without internet.

## Layers

| Folder in `src/scribnic/web/js` | What it does | What it may use |
|---|---|---|
| `core` | Talks to the box, keeps the consultations, reconnects | Nothing else; no screen |
| `text` | Every text, and how times are written | Nothing else |
| `components` | Draws the recorder, the transcript, the note, the list, the box's state | `text` |
| `screens`, `app.js` | Joins the core and the components into this web page | Everything |

A test checks that no layer uses one below it in the table.

The components are [Web Components](https://developer.mozilla.org/docs/Web/API/Web_components):
elements that the browser itself understands. There is no framework, no build, and
nothing runs on a server. Their styles neither leak out nor are changed by the page
around them, so they also fit inside another site's page.

| Element | Give it | It reports |
|---|---|---|
| `<scribnic-recorder>` | `state` | `record`, `finish`, `cancel` |
| `<scribnic-transcript>` | `text`, attribute `live` | |
| `<scribnic-note>` | `note`, `actions` | `edit`, `sign`, `reopen` |
| `<scribnic-consultations>` | `records`, `current`, `linkTo` | |
| `<scribnic-box-state>` | `state` | |

## Using them somewhere else

A browser extension or a desktop window keeps `core`, `text`, `components`, and
`tokens.css`, and replaces `screens` and `app.js`:

```js
import "./components/recorder.js";
import { Session } from "./core/session.js";

const session = await Session.open();
const recorder = document.querySelector("scribnic-recorder");
recorder.addEventListener("record", () => session.record());
session.addEventListener("change", () => {
  recorder.state = { mode: session.box.state === "ready" ? "ready" : "blocked" };
});
```

This has only been tried as a web page. An extension will also need permission to
reach the box's address, and the box must accept its origin.
