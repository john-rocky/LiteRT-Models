# Offline note search with hs-embed-1 and hs-rerank-1

Ask a question about your saved English notes. Try **Which way do I wheel my full-size bike onto the ferry?** Search initially favors the note about a folding bike. The reranker moves the note about the blue ramp to first place.

Tested on a Pixel 11 Pro with Android 17. After clearing the app's data and tapping **Download models**, the ferry question put the blue-ramp note first. In separate runs, the ferry question and two other questions from `app/src/test/resources/questions.tsv` (Q02 and Q35) each put the note that answers them first after reranking.

## Run it

Build the debug APK for an arm64 phone running Android 8.0 or later. With JDK 17, Android SDK 36 and build-tools 36.0.0 installed, run this command from this folder.

```sh
./gradlew --no-daemon :app:assembleDebug
```

Copy `app/build/outputs/apk/debug/app-debug.apk` to the phone and open it to install. Open **Notes Rerank**, tap **Download models**, and keep the app open while the progress reaches 100%. The five files take about 458 MB in private storage. When the progress line disappears, enter a question and tap **Ask**. To try it offline, turn off Wi-Fi and mobile data first. Under **Notes**, tap **Add note** or select a saved note to edit or delete it. The first installation starts with 40 example notes.

## When it does not work

- For an interrupted download or checksum error, tap **Download models** again. Verified files can be reused.
- Each question and each searchable note must fit 128 tokens. The notes list marks longer entries for editing. A question and each of its candidate notes must also fit 128 tokens together, including the three special tokens. Shorten the question or edit the note if a pair goes over 128 tokens.
- The reranker reads up to ten notes with the highest similarity. A note outside those cannot become the best answer. A relevance score expresses the model’s estimate and can be low even for the first note.
- Uninstalling the app removes the notes, vectors and model files in its private storage.

## How it works

Before loading the models, the app checks the SHA-256 of all five files. The pinned files, exact sizes, hashes and download URLs are in [the model manifest](app/src/main/assets/models.tsv). The app uses the smallest fitting embedder window, 64 or 128 tokens, and a reranker that reads up to 128 tokens.

SQLite stores each note and, once the note fits the limit, its 384-component embedding. Editing a note invalidates its vector. On **Ask**, LiteRT 2.3.0 runs on four CPU threads. First, the app sorts by cosine similarity and shows the first three cards. An amber **Search's pick** tag marks the first note. After 1.8 seconds, it reads up to ten question–note pairs and applies sigmoid to each output logit. The cards slide into relevance order. Up to three notes with relevance of at least 0.01 appear. The new leader gets a green **Best answer** tag. If the search’s first pick is still visible, its dimmed amber tag stays with it. The footer shows the phone model and the measured time from the start of reranking through the last inference call. The app sends only requests for the published model files. Searches, scores and saved notes stay on the phone. The recording mode below also writes the question, note IDs and scores to the phone's log, which a connected computer can read.

To record the screen without tapping **Ask**, install the models first, connect the phone with USB debugging, start your screen recorder, and run this command on the computer. It fills in the question, waits for the models and index, then shows the empty result area for half a second before starting the search. The app saves the full rankings, measured rerank time, backend and phone model as one JSON line in private `files/take.jsonl`, and logs the same line with tag `NotesRerankTake` (Android may shorten a very long log line). Each new take replaces the private file.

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

The JVM tests load the Kotlin tokenizer from each of the two tokenizer files and compare its output with unpadded int32 token fixtures and run the app’s actual scoring code for 40 questions. A small Python driver executes the JVM-prepared tensors through the Linux CPU LiteRT runtime. Kotlin computes cosines, selects candidates, applies sigmoid and sorts the results. Full scores and their largest differences from the reference scores in `app/src/test/resources/litert-scores.json` are written to `app/build/reports/parity/`.
