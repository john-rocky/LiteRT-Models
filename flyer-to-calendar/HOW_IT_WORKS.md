# How Flyer to Calendar works

The app turns the photo upright by its EXIF data and shrinks it if its longer side has more than 1,536 pixels. Ternary-Bonsai-2-2B then gets the photo with this request: "Read this poster and give the title of the event, its date, its time and its place, one per line." If the answer names several events, or has 9 lines or more, the model gets the photo again: "Read all the text on this poster, line by line." The model is made from Qwen3.5-2B, and most of its language weights are only -1, 0 or +1. It runs on the phone's GPU with LiteRT-LM 0.20.1.

Rules in the app then pick the title, date, time and place out of the model's lines ([Event.kt](app/src/main/java/io/github/johnrocky/flyertocalendar/Event.kt)) and make the list ([Events.kt](app/src/main/java/io/github/johnrocky/flyertocalendar/Events.kt)). The second answer is used if it gives several events, or if the first one had no date.

| On the flyer | In the app |
|---|---|
| `Doors 7pm, film 9pm` | 9 pm |
| `9:00 AM sign-in`, `9:30–11:30 AM workshop` | 9:30 to 11:30 am |
| `06:00 - 14:00` | 6 am to 2 pm |
| `6:00`, without am or pm | 6 pm |
| `Half seven in the evening` | 7:30 pm |
| `5/6` | June 5 if the phone puts the day first, May 6 if it puts the month first |
| `10.04.2027` | April 10 if the phone puts the day first, October 4 if it puts the month first |
| `Friday, 7 pm`, without a date | The first Friday from today on |
| `Every Friday, 7 pm` | The same Friday, once: the event does not repeat |
| `July 12–14`, `10 am to 4 pm` | Three entries, one a day |
| `Fri 5 March 7.30pm`, `Sat 6 March 2.30pm and 7.30pm` | Three entries, one for each start |
| `March 6 – April 25` (longer than a week) | Only March 6, all day |
| `June 26 • 3–8 pm`, `Rain date June 27`, `Register by June 1` | Only June 26, 3 to 8 pm |
| `Open 24/7` | No date |

- A list has at most 12 entries. Each gets the title and the place that the app finds beside its date or hour, or else those of the whole sheet.
- The title of a single event is mostly the last line above the date that does not look like a place, a price or a sponsor.
- For its place, a line with a label such as "Venue:" or "@" comes first, then one with a word such as "theater" or "hall".
- Without a year, the app takes the next such day from today on. `10.04.` without a year is read only if the phone puts the day first.
- For a date with a slash, the app takes the other order if only that one is a date (`25/6` on a phone that puts the month first) or fits the weekday before it.
- A weekday without a date is not read if the flyer names another weekday or has words such as "closed" or "opening hours". Several weekdays are read only with "this": `This Saturday` and `This Sunday` on one flyer give two entries.
- If the weekday before the date does not fit it, the app says so.
- An event without a start time becomes an all-day event. With a start but no end, it gets one hour.
- **Add all** hands your calendar app one file with all the events. On a Snapdragon Galaxy S26, the Samsung calendar shows them in a list with the button **Save to Calendar**, and nothing is saved before you tap it. We have not seen a list open in another calendar app.

## How often it is right

We counted on 220 made-up flyers and schedules in English. An AI wrote them without seeing the app or its code; we told it what counts as one entry. A computer drew them: none is a photo.

- 100 flyers with one event each. About half also print another hour, such as doors or registration. The rules were finished before this count.
- 120 other sheets: 40 schedules with 93 events, 30 sheets with one event on several days or at several hours (81 entries), 35 flyers with one event, and 15 without any.

Those in US style (20 of the 100, 21 of the 120) were read with the app set to US English. The others are written as in the UK, Ireland, Australia, India, Germany and France, and were read with British English.

| Right on a Snapdragon Galaxy S26 | Rules of 0.1, on the same answers | Rules of 0.2 |
|---|---|---|
| Date and time, 100 flyers with one event | 55 | 88 |
| All four fields, the same 100 flyers | 42 | 77 |
| Date and start, 93 events on 40 schedules | one event per photo | 73 |
| All four fields, the same 93 events | one event per photo | 43 |
| Date and start, 81 entries on 30 sheets with one event | one entry per photo | 73 |
| All four fields, the same 81 entries | one entry per photo | 68 |

Of these 70 sheets, 62 became a list, 5 gave one event and 3 gave nothing; the app also gave 3 entries that are not on them. Of the 35 flyers with one event, the date and time were right on 27 and all four fields on 23; 2 became a list and 3 gave nothing. Of the 100, 6 became a list. On 4 of the 15 sheets without an event, the app still gave an entry, for example for `Flat to let` with `Available from 01.03.2027`. A time counts as right only if its start and its end are; a title or a place, if its letters and digits are the same.

On 15 real old theater posters that print a date ([event-posters-real](https://huggingface.co/datasets/TomDaCat/event-posters-real), 19 posters, 18 in the public domain and 1 under CC BY 4.0), the app got the day and month right on all 15 (of several days, the first), the title on 11, the place on 10, and the time on 7 of the 8 that print one. We knew these posters when we made the rules.

## On the phone

On a Snapdragon Galaxy S26, once the model and the photo were ready, the app read a flyer in 2.0 to 9.3 s, with a median of 2.6 s, and a sheet with several entries, mostly with two requests, in 2.2 to 9.6 s, with a median of 5.6 s (one after the other). It used about 4.7 GB of memory after a schedule.
