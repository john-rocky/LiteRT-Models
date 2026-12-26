# How Text Finder works

The app loads each photo at full size, or at half its width and height or less if it has more than 16 million pixels. It then turns the photo upright if its file has an EXIF orientation tag. The detector, `ppocrv6_small_det_640_fp32.tflite`, takes the photo resized to 640 × 640 and finds the text lines. The app cuts out each line and scales it to 48 pixels high. It then runs the narrowest of the three recognizers (320, 640 or 960 pixels wide) that fits the line. A line wider than 960 pixels is split into pieces.

A recognizer gives a probability for each of the 18,710 entries in `characters.json` at each position. The app decodes them with greedy CTC and drops lines that score below 0.5. All four models run with the LiteRT `CompiledModel` API on the CPU. The pre- and post-processing is ported from [litert-ocr](https://github.com/john-rocky/litert-ocr) (Apache-2.0).

On a Snapdragon Galaxy S26, after one run that was not counted, the app read 30 drawn pictures in 15.7 s and then in 18.0 s, from the start of the first read to the end of the last. The screen was being recorded, and both times include updating the grid during reading.

The pictures show notices, cards and labels in English, 1080 × 1440 pixels each. Their text was chosen and sized in trials on a computer until the same models read every line, so this is not an accuracy test; on that phone, the app read every line exactly.

Real photos are harder. On the same phone, the app read public photos in which people have marked the text. A script then searched the lines the app had read, by the app's own rule, for each marked word of four or more characters, and counted how often that found the photo:

- 100 photos of receipts (the test set of [CORD](https://github.com/clovaai/cord)): 1,595 of 1,679 words (95%). The marks cover items, prices and totals, not the name of the shop.
- 80 everyday photos (from the validation set of [TextOCR](https://textvqa.org/textocr/)): 2,583 of 3,214 words (80%). Most of these words are in 14 photos with more than 60 of them each, such as book pages: there it found 87%, and in the other photos 63%.
