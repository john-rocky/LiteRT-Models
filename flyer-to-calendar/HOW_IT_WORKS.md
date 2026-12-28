# How Flyer to Calendar works

The app turns the photo upright by its EXIF data and shrinks it if its longer side has more than 1,536 pixels. Ternary-Bonsai-2-2B then gets the photo with this request: "Read this poster and give the title of the event, its date, its time and its place, one per line." The model is made from Qwen3.5-2B, and most of its language weights are only -1, 0 or +1. It runs on the phone's GPU with LiteRT-LM 0.20.1.

The model can write more than four lines, so rules in the app pick the fields ([Event.kt](app/src/main/java/io/github/johnrocky/flyertocalendar/Event.kt)). If the model names the title or the date ("Title:", "Date:"), the app takes the named lines. If not, it looks for the first date, takes the title mostly from the lines above it, and finds the place by words such as "theater" or "hall", or else takes a line after the date.

- Without a year on the flyer, the app takes the next such day from today on.
- In a date like 5/6, the phone's date format says which number is the month. The app takes the other order if only that one is a date or fits a weekday on the same line.
- If the line with the date also gives a weekday that does not fit, the app says so.
- An event without a start time becomes an all-day event. With a start but no end, it gets one hour.

## How often it is right

We counted on 19 old theater posters, mostly from the 1930s ([event-posters-real](https://huggingface.co/datasets/TomDaCat/event-posters-real), 18 in the public domain and 1 under CC BY 4.0). 15 of them print a date, and 8 of these also a time.

| Right | Date, of 15 | Time, of 8 | Title, of 15 | Place, of 15 |
|---|---|---|---|---|
| Snapdragon Galaxy S26 | 15 | 7 | 14 | 12 |

This is not a test on new posters: we made the rules while looking at the model's answers for these 19. On the four without a date, the app invented none. Titles that are not exact count as right: four of the 14. A date counts as right if it is the first day printed: six of the 15 posters print more than one.

## On the phone

On a Snapdragon Galaxy S26, once the model and the photo were ready, the app read a flyer in 2.0 to 3.5 s (13 readings of four made-up flyers, one of them the app's example). It used 4.6 GB of memory. The 19 old posters took 1.8 to 12.5 s each, with a median of 5.6 s, on a warm phone.
