# t0-gamma Forecast

Forecast the next 64 steps of a single time series on an Android phone. The chart shows the median and the 10–90 % band. You can also hide the last 64 values and compare them with the forecast.

The app uses [The Forecasting Company's t0-gamma](https://huggingface.co/litert-community/t0-gamma) (Apache-2.0) through LiteRT 2.3.0 `CompiledModel` on four CPU threads. All forecasting and scoring happen on the phone.

Tested on a Pixel 11 Pro with Android 17, with the model installed by `scripts/install_to_device.sh` as shown below. The script stopped when the app was not installed yet, and it refused a missing file and a file of the wrong size. The app refused a model file of the wrong size with a message. Without the model, Forecast shows the missing-model message. With the model, **Daily sales** gives a forecast, and with **Hide the last 64** on, 54 of the 64 hidden days fall inside the 10–90 % band. The app was not tried on another phone.

## Build and install

Use JDK 17, Android SDK 35 with Build Tools 35.0.0, `adb`, Bash and the Hugging Face CLI (`hf`). Before building, set `ANDROID_HOME` to the SDK folder or put `sdk.dir=<path>` in `t0gamma/local.properties`.

Connect an arm64-v8a Android device running Android 8.0 (API 26) or newer with USB debugging enabled. If multiple devices are connected, set `ANDROID_SERIAL` to select one. A forecast used about 2.1 GiB of resident memory on the Pixel 11 Pro.

From the directory containing `t0gamma/`, run the following commands.

```bash
cd t0gamma
./gradlew :app:assembleDebug
adb install app/build/outputs/apk/debug/app-debug.apk
hf download litert-community/t0-gamma t0-gamma-fp32.tflite --local-dir ./model
./scripts/install_to_device.sh ./model
```

The debug build keeps the screen on and, on Android 8.1 or newer, stays above the lock screen. It accepts the boolean launch extra `demo` to run the **Daily sales** example automatically.

Install the app first. Pass the model installer a folder containing `t0-gamma-fp32.tflite`.

1. The installer checks that the local file is exactly 1,022,984,064 bytes and that the app is installed. If the app's external files folder is missing, it starts the app once and waits for the app to create the folder.
2. It lists the folder and stops if a directory named `t0-gamma-fp32.tflite` exists there.
3. It pushes the model directly to `/sdcard/Android/data/com.t0gamma/files/t0-gamma-fp32.tflite`, then checks the size and verifies that the upload is a regular file. If the file has the wrong size, the installer removes it and reports failure.

The phone needs space for one model file (about 1.0 GB). A replacement pushes the new file to the same path. If the push is interrupted, it can leave a partial file. Run `./scripts/install_to_device.sh ./model` again to finish the installation.

The app rechecks the file on resume and before each forecast. It refuses to compile a model whose size differs from 1,022,984,064 bytes. Once the installer succeeds, you can tap **Forecast** without restarting the app.

To run the JVM tests for model size, parsing, context preparation and band counting, use `./gradlew :app:testDebugUnitTest`. They require no model file or phone.

## Use the app

1. Paste numbers in chronological order, tap **Open file** for a UTF-8 text or CSV file up to 4 MB, or select **Examples → Daily sales**. The example contains 576 days of sales from a fictional shop.
2. Leave **Hide the last 64** off to forecast beyond the series. Turn it on to reserve the final 64 values for comparison. This requires at least 80 values in total.
3. Tap **Forecast**. The grey line shows up to 128 steps of history, and the dashed line marks the last input step. The blue line shows the median and the shaded area shows the 10th to 90th percentiles.

With the switch on, the grey line continues into the forecast with the hidden values. For **Daily sales**, the model sees days 1–512 and the chart compares its predictions with days 513–576. The line “Hidden 64 days: N inside the 10–90 % band” counts each finite value between its own day's lower and upper bounds, including either bound. Missing days leave gaps and do not count.

### Input rules

Files and pasted text can contain up to 100,000 series values and 100,000 lines. The line count includes headers and blank lines. A final line ending adds no extra line. If either limit is exceeded, the editor keeps its previous text.

Separate numbers with commas, spaces, semicolons, tabs or new lines. For an unambiguous list, use one row or one value per line. CSV quoting is unsupported.

The app removes a leading byte order mark and applies Unicode NFKC normalization. Full-width digits, periods and minus signs become ASCII. Full-width commas (`，`) and semicolons (`；`) become column and list separators. An ideographic space (`　`) becomes a space and separates list values. The Japanese comma (`、`) and full stop (`。`) remain unchanged and do not separate values.

- With one value per line, an optional header must be a single token such as `sales`. Internal blank lines count as missing steps.
- For a table, separate columns with commas, semicolons or tabs. Use at least two rows of the same width and put the series in the last column. Two columns always count as a table. Three or more columns count as a table only with a header or a text label in the first column of any row. Otherwise the app reads all fields as a list in row order.
- The app skips the first row of a table as a header if its last field is neither a number nor a missing marker. The same rule applies to a single column. Use `NaN` to preserve a missing step in a list. Empty table cells, `NA`, `N/A`, `null`, `none`, `-`, `?` and infinite values also count as missing.

After reserving any hidden days, the app uses the last 512 steps and notes any trimming below the chart. At least 16 of these steps must be observed. Shorter inputs get leading NaNs. The app passes raw float32 values to `serving_default` as `context` of shape `[1, 512]`. The model handles scaling and returns `quantiles` of shape `[1, 64, 21]` in the original units. The app reads indices 2, 10 and 18 at each step.

## Refusal messages

The app fills in the counts, field text and error details shown as placeholders below.

| Condition | Message |
| --- | --- |
| Empty input | Paste a series first: numbers separated by commas, spaces or new lines. |
| More than 100,000 values | The series has more than 100,000 values. |
| More than 100,000 lines | The input has more than 100,000 lines. |
| Invalid field | Value N ("…") is not a number. Write NaN for a missing value. |
| Fewer than 16 values | The series has N values; this sample needs at least 16. |
| Too short for comparison | Hiding the last 64 values requires at least 80 values so that 16 remain for the forecast. |
| Too few observations | Only N of M values in the context are numbers; this sample needs at least 16 observed values (empty, NaN and infinite values are missing). |
| File read error | Could not read the file: … |
| File too large | Could not read the file: The file is larger than 4 MB. |
| Example unavailable | Could not read the example: … |
| External storage unavailable | External storage is unavailable. Try again when the phone can access the model folder. |
| Missing model | Model file not found: /sdcard/Android/data/com.t0gamma/files/t0-gamma-fp32.tflite. Install the model with scripts/install_to_device.sh (README), then try again. |
| Wrong model size | The model file must be 1,022,984,064 bytes. Reinstall it with scripts/install_to_device.sh (README), then try again. |
| Compilation failure | The CPU could not compile the graph: … |
| Wrong input tensor | t0-gamma-fp32.tflite: tensor context is …, expected FLOAT [1, 512] |
| Wrong output tensor | t0-gamma-fp32.tflite: tensor quantiles is …, expected FLOAT [1, 64, 21] |
| Inference failure | The CPU failed while running the graph: … |
| NaN output | The forecast is not finite on the CPU (forecast produced N NaN values). |
| Infinite output | The forecast is not finite on the CPU (forecast produced N non-finite values). |

For files, the app prefixes either input limit message with `Could not read the file: `. For a read exception, it follows that prefix with the exception text or, if blank, the exception class name. If the provider returns no stream, the detail is `The file could not be opened.`

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing and attribution.
