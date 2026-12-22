# The clinician's web page

The AI box on the desk has the microphone and the models. This page is what the
clinician uses during a consultation: it tells the box to record and to stop, shows
the transcript as it arrives, and lets them edit and sign the note. The interface is
in Spanish.

The page never opens a microphone. The only audio it handles is a WAV file that the
clinician chooses to send to the box.

## Open it

The page is a folder of static files, `src/scribnic/web`. There is nothing to build
or install. It works in two places:

- **From the box.** Open the box's address in a browser.
- **From the clinician's computer.** Serve the folder and point it at the box:

  ```bash
  python3 -m http.server 8000 --bind 127.0.0.1 --directory src/scribnic/web
  ```

  Open `http://127.0.0.1:8000` and type the box's address and access code. The box
  must accept requests from that page's origin (CORS). A page opened over `https`
  cannot talk to a box on plain `http`; browsers block it.

The browser remembers the address and code until you choose "Olvidar dirección y
código".

## What happens to a consultation

1. **Grabar** records with the box's microphone. **Subir WAV** sends a file instead.
2. The transcript grows. **Terminar** ends the recording and the box writes the note.
   The page saves both and deletes the box's copy, recording included.
3. The note opens beside the transcript. Edits are saved with every keystroke.
4. **Firmar nota** stores the text and the time, and locks it. **Reabrir para editar**
   unlocks it and keeps the earlier signed text.
5. **Copiar nota** or **Descargar** takes the signed text out. Nothing is sent to the
   health record yet.

"Firmar" is a lock with a timestamp. It is not a legal electronic signature.

If the connection drops, the box keeps recording and the page reconnects by itself.
Closing or reloading the page does not stop the box either.

## Where the data is

| Place | What | How to delete it |
|---|---|---|
| The box | Audio, transcript, original note | By itself: when the page has saved the result, or a day later if it never does |
| This browser | Transcript, note, signed versions, access code | "Borrar de aquí"; "Olvidar dirección y código" for the code |

The browser's copy is **not encrypted**. Anyone who can use that browser profile can
read it. Browsers may also discard stored data when the disk is full, and Safari may
do so after a week without visits. Treat it as a work table, not as an archive.

So this browser has the only copy. The page deletes nothing from the box until it has
read the result back from its own storage. If the box does not answer, or the browser
could not save, the box keeps its copy and the page tries again.

## Development

`tests/fake_box.py` imitates the box with an invented consultation. It needs only
Python:

```bash
python tests/fake_box.py --scenario normal --speed 5
```

Open the printed address with the code `demo`. Press Enter in the terminal to cut the
network and again to restore it. `--help` lists the other scenarios: models loading,
box busy, failed note, empty transcript, and text with hostile HTML.

The browser tests need Playwright, which is not a project dependency. The ordinary
test run skips them:

```bash
uvx playwright install chromium-headless-shell
uv run --no-project --with playwright python -m unittest discover \
    -s tests -p "test_web_*.py" -v
```

Where to change things, inside `src/scribnic/web/js`:

- `text/strings.js`: every text. Add a language here.
- `screens/note_actions.js`: what can be done with a signed note. An EHR adapter goes
  here.
- `core/consultation.js`: the states of a consultation, as pure functions.
- `core/follow.js`: reconnection. `core/session.js`: everything else the page can do.
- `components`: what the page is made of. [web_design.md](web_design.md) explains the
  look, the layers, and how to use the components outside this page.

Transcripts and notes are model output. Insert them as text, never as HTML. The
page's Content-Security-Policy blocks inline scripts and other hosts' scripts as a
second barrier.
