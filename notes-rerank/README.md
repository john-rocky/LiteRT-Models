# Offline note search with hs-embed-1 and hs-rerank-1

Ask a question about your saved English notes. Try **Which way do I wheel my full-size bike onto the ferry?** Search initially favors the note about a folding bike. The reranker moves the note about the blue ramp to first place.

CHECKED_ON: pending

## Run it

Build the debug APK for an arm64 phone running Android 8.0 or later. With JDK 17, Android SDK 36 and build-tools 36.0.0 installed, run this command from this folder.

```sh
./gradlew --no-daemon :app:assembleDebug
```

Copy `app/build/outputs/apk/debug/app-debug.apk` to the phone and open it to install. Open **Notes Rerank**, tap **Download models**, and keep the app open while the progress reaches 100%. The five files take about 458 MB in private storage. After the index is built, enter a question and tap **Ask**. To try it offline, turn off Wi-Fi and mobile data first. Under **Notes**, tap **Add note** or select a saved note to edit or delete it. The first installation starts with 40 example notes.

## When it does not work

- For an interrupted download or checksum error, tap **Download models** again. Verified files can be reused.
- Each question and each searchable note must fit 128 tokens. The notes list marks longer entries for editing. A question and each of its ten candidates must also fit 128 tokens together, including the three special tokens. Shorten the question or edit the note if a pair exceeds the window.
- The reranker reads the ten highest-similarity notes. A note outside those ten cannot become the best answer. A relevance score expresses the model’s estimate and can be low even for the first note.
- Uninstalling the app removes the notes, vectors and model files in its private storage.

## How it works

The phone checks the SHA-256 of every graph and both tokenizers before loading them. The pinned files, exact sizes, hashes and download URLs are in [the model manifest](app/src/main/assets/models.tsv). The two tokenizer files have identical BPE rules, vocabulary and templates once truncation is disabled. The app shares one copy of the lookup tables. It uses the smallest fitting embedder window, 64 or 128 tokens, and an L128 reranker. The longest pair across all 40 example questions and 40 notes is 53 tokens.

SQLite stores each note and its 384-component embedding. Editing a note invalidates its vector. On **Ask**, LiteRT 2.3.0 runs on four CPU threads. First, the app sorts by cosine similarity and shows the first three cards. An amber **Search's pick** tag marks the first note. After 1.8 seconds, it reads the top ten question–note pairs and applies sigmoid to each output logit. The cards slide into relevance order over 500 ms. Up to three notes with relevance of at least 0.01 appear. The new leader gets a green **Best answer** tag. If the search’s first pick is still visible, its dimmed amber tag stays with it. The footer shows the phone model and the measured time from the start of step two through the last inference call. The app sends only requests for the published model files. Searches, scores and saved notes stay on the phone.

To record the screen without tapping **Ask**, install the models first, start your screen recorder, and run this command. It fills in the question, waits for the models and index, then shows the empty result area for half a second before starting the search. Both stages run automatically. The app saves the full rankings, measured rerank time, backend and phone model as one JSON line in private `files/take.jsonl` and in logcat with tag `NotesRerankTake`. Each new take replaces the private file.

```sh
adb shell am start -n com.johnrocky.notesrerank/.MainActivity --es query '"Which way do I wheel my full-size bike onto the ferry?"' --ez autostart true
```

## Tests

On Linux x86-64, use Python 3.12 with `ai-edge-litert==2.3.0` and `numpy==2.5.4`. Export `NOTES_PYTHON` with that interpreter’s absolute path. Run the following from this folder to fetch the same files and run the tests.

```bash
export NOTES_MODELS="$PWD/build/models"
while IFS=$'\t' read -r path bytes sha url; do
  mkdir -p "$NOTES_MODELS/${path%/*}"
  curl -fL --retry 3 "$url" -o "$NOTES_MODELS/$path"
  echo "$sha  $NOTES_MODELS/$path" | sha256sum -c -
done < <(tail -n +2 app/src/main/assets/models.tsv)
./gradlew :app:testDebugUnitTest
```

The JVM tests compare both Kotlin encoders with unpadded int32 token fixtures and run the app’s actual scoring code for 40 questions. A small Python driver executes the JVM-prepared tensors through the Linux CPU LiteRT runtime. Kotlin computes cosines, selects candidates, applies sigmoid and sorts the results. Full scores and the largest differences are written to `app/build/reports/parity/`. To regenerate the token fixtures, install `tokenizers==0.23.3` in the same environment and run `"$NOTES_PYTHON" tools/token_fixtures.py "$NOTES_MODELS"`.
