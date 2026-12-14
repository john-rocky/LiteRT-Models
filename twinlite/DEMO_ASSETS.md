# Demo video (TwinLiteNet)

The demo app plays `app/src/main/assets/demo_road.mp4`, which is not in the repository
(`**/assets/*.mp4` is gitignored): put an mp4 of a road seen from a vehicle there, one you
are free to use, and build the app. Without it the app loads the model and then says that
the video is missing. Both build flavors read the same file, so the GPU and NPU runs play the same
video and the comparison does not depend on where a camera was pointed.
