# Local JSON API

Two Android apps that use a model running on your phone. **Local JSON API** runs LiquidAI's LFM3-Omni-2B through LiteRT-LM 0.20.1 and serves OpenAI Chat Completions at `http://127.0.0.1:8080`. **Expense form** sends a note to that server through the official OpenAI Java SDK with `response_format: json_schema` and fills in five expense fields from the answer. The sample needs Android 12 or later (API 31) on a 64-bit device; the LiteRT-LM library ships for arm64-v8a and x86_64. It was tested on a Galaxy S26. Once the model is on the phone, both apps work in airplane mode.

## Quick start

Install a Java Development Kit (JDK; the build was tested with JDK 25) and the Android SDK with platform 36 and Platform-Tools. Set `JAVA_HOME` to the JDK and `ANDROID_HOME` to the SDK root, or set `sdk.dir` in `local.properties` for the SDK. Put Android Debug Bridge (`adb`) on your `PATH` and allow USB debugging on the phone. With several phones attached, run `export ANDROID_SERIAL=YOUR_SERIAL` with the serial from `adb devices`. Build and install both apps from this directory.

```sh
./gradlew --no-daemon :app:assembleDebug :caller:assembleDebug &&
adb install -r app/build/outputs/apk/debug/app-debug.apk &&
adb install -r caller/build/outputs/apk/debug/caller-debug.apk &&
adb shell am start -n io.github.johnrocky.localjson/.MainActivity
```

**Local JSON API** downloads and checks the model the first time, unless you copied it over USB as shown below. Leave space for the 3,226,812,416-byte model and the runtime's cache. When it says **READY**, tap **Start server**. Open **Expense form**, enter your own note or choose an example, and tap **Fill the form**. The example notes and their shop names are made up for this sample. The five fields are the model's reading and can be wrong.

The first build with empty caches needs internet access to download Gradle and the build dependencies. The two debug APKs are also available as release assets.

## When it does not work

- **No device, or `unauthorized`, in `adb devices`**. Turn on USB debugging in Developer options and accept the computer's key on the phone.
- **The download fails**. Tap **Retry**. The download resumes when the host returns the missing range, or starts over when the host returns the whole file. You can also copy the model over USB.
- **A copied model fails the check**. Copy it again with the USB steps below, or tap **Retry** to download it again.
- **Port 8080 is busy**. Local JSON API moves to the next free port and shows the address on its Server card. Expense form expects port 8080 and shows an error such as “Could not read the local API response.” while something else holds that port. Stop whatever holds that port, then tap **Stop** and **Start server** in Local JSON API to reclaim it. The **OpenAI SDK** screen in Local JSON API uses the port on the card by itself.
- **The server is off**. Expense form shows “Local JSON API is not running on this phone. Open it and press Start server.”
- **The answer cannot be read as an expense**. Expense form shows the error and keeps the raw answer under **Model output**.

## Load the model over USB

Install Local JSON API using the quick start, or install its debug APK from a release with `adb install path/to/the.apk`. Open it once, so that Android makes its files folder. Then download the model to your computer.

```sh
name=LFM3-Omni-2B_int8.litertlm
model="$PWD/$name"
curl -fL -C - -o "$model" \
  "https://huggingface.co/litert-community/LFM3-Omni-2B-LiteRT/resolve/ea75754fc2ccbd9573b66ff64b16c3774c53bbaa/$name"
```

If you already have the file, skip `curl` and set `model` to its path instead. In the same shell, stop the app and push the model into its files folder.

```sh
app=io.github.johnrocky.localjson
name=LFM3-Omni-2B_int8.litertlm
adb shell am force-stop "$app" &&
adb push "$model" "/sdcard/Android/data/$app/files/$name"
```

Open Local JSON API again and wait for **READY**. The model's SHA-256 is `2bb3ecc360523afc420895f1d5fd1b490dbe93608add532bae9e004b880f6c56`. The app checks the size and checksum and reuses a successful check when the file's path, size, modification time, and expected checksum match.

## Use it from your own code

Add `.baseUrl("http://127.0.0.1:8080/v1")` to `OpenAIOkHttpClient.builder()` in an app on the same phone. Use `.apiKey("local")` as the key; the server does not check it. If the Server card shows another port, use that port in the URL. Your app needs the `INTERNET` permission and a network security config that allows cleartext traffic to `127.0.0.1`, as both apps here have (`res/xml/network_security_config.xml`).

Start the server, then forward its port to your computer over USB and send a request.

```sh
adb forward tcp:8080 tcp:8080 &&
curl -fsS http://127.0.0.1:8080/v1/models &&
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lfm3-omni-2b","messages":[{"role":"user","content":"Extract the merchant and the total from this expense as JSON. Copy the merchant name exactly as written. Expense: Lunch at Blue Fern Cafe, 18.40 USD."}],"response_format":{"type":"json_schema","json_schema":{"name":"expense","schema":{"type":"object","properties":{"merchant":{"type":"string"},"total":{"type":"number"}},"required":["merchant","total"],"additionalProperties":false}}}}'
```

The second `curl` prints the whole response, and the answer is the string in `choices[0].message.content`. On a Galaxy S26 it was `{"merchant":"Blue Fern Cafe","total":18.40}`. The schema makes the answer a string `merchant` and a number `total` with no other fields. What goes into them comes from the message, so say there what to extract.

If the server uses another port, change the second (phone-side) port in `adb forward`. The server listens only on the phone's loopback interface.

- `GET /v1/models` lists `lfm3-omni-2b`. The `model` field in a completion request is accepted as a label and the same local model handles every request.
- `POST /v1/chat/completions` accepts `messages` with `system`, `user`, and `assistant` roles. Content can be a string or an array of text parts. The last message other than `system` must come from the user. The server keeps no history, so send the whole conversation with each request.
- Completions accept `temperature`, `top_p`, `max_tokens`, `seed`, and `stream`. `stream: true` returns server-sent events ending with `[DONE]`. The default `temperature` is `0` (greedy decoding, where `top_p` has no effect) and the default `max_tokens` is `512`.
- `response_format` accepts `json_schema` with a schema object in `json_schema.schema`, `json_object` for any JSON object, or `text` for a plain-text reply. Leaving it out also gives a plain-text reply.
- This sample supports text only. A content part that is not text is rejected. Tools and function calls, embeddings, the Responses API, and other endpoints are unsupported; unknown request fields such as `tools` are ignored.

## How the JSON is kept to the schema

For `json_schema`, the server passes the supplied schema to LiteRT-LM's constrained decoding with `ResponseFormat.json(schema)`. For `json_object`, it passes `{"type":"object"}`. When using either format, it adds one line to the system text asking for compact JSON with no spaces outside strings.

## Model licence

LFM3-Omni-2B is LiquidAI's model, released under the LFM Open License v1.0 (`lfm1.0` on the model cards). The app downloads the LiteRT-LM conversion from litert-community. [Original model](https://huggingface.co/LiquidAI/LFM3-Omni-2B) · [Licence](https://huggingface.co/litert-community/LFM3-Omni-2B-LiteRT/blob/main/LICENSE)
