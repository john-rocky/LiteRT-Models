# How Follow Crop works

Google's MediaPipe Mask Tracker (`com.google.mediapipe:tasks-vision:1.5.0`) looks for the subject's outline, and plain Kotlin moves a 9:16 frame after it. The model is Meta's EdgeTAM (`edgetam_S512_m2_fp16.task`). It runs on the phone's GPU with LiteRT 2.4.2.

## The tracker sits in a Media3 effect

ExoPlayer plays the video through one `GlEffect` ([FollowEffect.kt](app/src/main/java/io/github/johnrocky/followcrop/FollowEffect.kt)). The tracker gets a copy 640 pixels wide; both videos on the screen are drawn from the full-size picture.

A tap gives the tracker one point; `timeMs` counts from it ([Follower.kt](app/src/main/java/io/github/johnrocky/followcrop/Follower.kt)):

```kotlin
if (timeMs == 0L) {
    tracker.reset()
    tracker.addObject(1, ObjectSelection.ofPositivePoint(x, y))
}
val result = tracker.trackForVideo(frame, timeMs)
```

If tracking is too slow for every picture, the app tracks every second one, or fewer. In between, the frame moves on as the subject last moved.

## Two paths for the frame

The frame ([CropPath.kt](app/src/main/java/io/github/johnrocky/followcrop/CropPath.kt)) aims to show all of a subject that fits, with its centre in the middle third (for a wide one, a point nearer one end).

The live view uses `LivePath`, which knows only the past. The finished video that plays after **Save the tall video** and the saved file use `finalPath`, which knows the whole way ([TallVideo.kt](app/src/main/java/io/github/johnrocky/followcrop/TallVideo.kt)):

```kotlin
fun effects(): List<Effect> = listOf(
    TallCrop(path, durationUs),
    Presentation.createForWidthAndHeight(1080, 1920, Presentation.LAYOUT_STRETCH_TO_FIT)
)
```

Call it once for ExoPlayer and once for Transformer: `Presentation` keeps a mutable matrix.

## A subject wider than the frame

The subject then fills the frame, which shifts towards the end that is lower in the picture ([Aim.kt](app/src/main/java/io/github/johnrocky/followcrop/Aim.kt)): in the cat video, the end with the head. The head can still be cut.

## No internet permission

MediaPipe's library adds the `INTERNET` permission to send usage numbers, [never pictures](https://developers.google.com/edge/mediapipe/solutions/privacy), to Google. The app's manifest removes it with `tools:node="remove"`.

## On a Snapdragon Galaxy S26

With the cat video (24 pictures a second), in five filmed runs:

- The tracker took 29 to 34 ms for a picture (medians) and saw nearly all.
- The first followed picture came 0.09 to 0.12 s after the tap.
- 4.6 to 4.7 s of tall video were saved in 0.5 to 0.6 s.

The app used about 0.6 GB of memory.

Before we built the app, we tried the tracker on twelve clips. It found the subject in every picture of eleven, and in 54 of 75 of the twelfth, a distant kayak in rough water.

If the GPU cannot be opened, the app uses the CPU (not tested on a phone).
