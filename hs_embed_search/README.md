# Offline document search with hs-embed-1

Type or paste your own notes under **Documents**, or try the 30 Japanese travel documents included with the app. For example, ask **What day can I pick up my forwarded luggage at my hotel in Kanazawa?** The matching delivery receipt gives the pickup date, December 11.

On a Snapdragon Galaxy S26, the app returned the delivery receipt first in all three recorded searches.

## Run it

Use JDK 17, Android SDK 35 with build-tools 35.0.0, the Hugging Face CLI (`hf`) and Android platform-tools (`adb`). The app needs arm64 Android 8.0 or later and was tested on Android 16. From this folder, run the following in Bash. Keep this shell open for installation and tests.

```bash
MODEL_DIR=$(mktemp -d "${TMPDIR:-/tmp}/hs-embed.XXXXXX")
files=(hs_embed_1_L64_fp16_int8emb.tflite hs_embed_1_L128_fp16_int8emb.tflite tokenizer.json)
hf download litert-community/hs-embed-1 "${files[@]}" --revision ff2368672224e5dcef3f520ae5167288269e6c66 --local-dir "$MODEL_DIR"
./gradlew --no-daemon :app:assembleDebug
```

The two model files and the tokenizer come from the [LiteRT files for hs-embed-1](https://huggingface.co/litert-community/hs-embed-1/tree/ff2368672224e5dcef3f520ae5167288269e6c66).

| File | Bytes | SHA-256 |
|---|---:|---|
| `hs_embed_1_L64_fp16_int8emb.tflite` | 128,340,864 | `ce2cd4bd33d6587ebbfdb6f3cfd164f354268ed24cc9a78988d02c1a4b015088` |
| `hs_embed_1_L128_fp16_int8emb.tflite` | 128,554,512 | `4f9118d8fe9305f886dc446ef95a3bdfc8df3af3d9a942951d916c4fef3be0ff` |
| `tokenizer.json` | 34,363,286 | `f34b44a6dc8a0eef651bfa10e8325057530152606a69d9c3b6ae02efb1558f0a` |

Connect a development phone with USB debugging enabled. Set `SERIAL` to its adb serial.

```bash
: "${SERIAL:?Set SERIAL to the development phone serial}"
pkg=com.johnrocky.documentsearch
user_id=$(adb -s "$SERIAL" shell -n 'am get-current-user' </dev/null)
adb -s "$SERIAL" install --user "$user_id" app/build/outputs/apk/debug/app-debug.apk
adb -s "$SERIAL" shell -n "run-as $pkg --user $user_id mkdir -p files/models" </dev/null
scratch=/data/local/tmp/hs-search-${MODEL_DIR##*.}
adb -s "$SERIAL" shell -n "mkdir -m 700 $scratch" </dev/null
for name in "${files[@]}"; do
  adb -s "$SERIAL" push "$MODEL_DIR/$name" "$scratch/payload"
  adb -s "$SERIAL" shell -n "cat $scratch/payload | run-as $pkg --user $user_id sh -c 'cat > files/models/$name.part && mv files/models/$name.part files/models/$name'" </dev/null
  adb -s "$SERIAL" shell -n "run-as $pkg --user $user_id sha256sum files/models/$name" </dev/null
done
adb -s "$SERIAL" shell -n "rm $scratch/payload && rmdir $scratch" </dev/null
adb -s "$SERIAL" shell -n "am start -W --user $user_id -n $pkg/.MainActivity" </dev/null
```

Tap **Search** after entering a question. The first search builds the index. You can disconnect the phone and search offline. Tap a saved document under **Documents** to edit or delete it.

## When it does not work

- If a file is missing, incomplete or unreadable, replace the named file in `files/models` and reopen the app. A digest error also names the file to replace.
- Each question or document fits at most 128 tokens including the start and end tokens. Oversized documents are listed as skipped and remain editable. Split very large pastes into smaller entries.
- Uninstalling removes the private documents, model files and index.

## How it works

The app reads the publisher's BPE vocabulary, added tokens and merge rules from `tokenizer.json`. It uses the smallest fitting window, 64 or 128 tokens. LiteRT 2.3.0 CompiledModel runs on four CPU threads with padded int32 IDs and a float32 attention mask, and returns a 384-component embedding.

SQLite stores each document and its vector. Editing a document invalidates its vector. Search ranks by descending cosine similarity, preserving insertion order on ties. The screen shows the five highest-scoring documents. Query embedding and ranking times exclude indexing and word counting.

The screen also counts the documents that share an ASCII word or number with the question ([Search.kt](app/src/main/java/com/johnrocky/documentsearch/Search.kt)). Japanese script alone contributes no such words. This count helps interpret results and does not affect the ranking.

## Tests

Run the JVM tests from the same shell with the downloaded tokenizer.

```bash
./gradlew --no-daemon "-Psearch.tokenizer=$MODEL_DIR/tokenizer.json" :app:testDebugUnitTest
```
