<!-- Adding a model: add its row and section here, and its name to the task table in README.md. -->

LiteRT is Google's on-device ML runtime and the successor to TensorFlow Lite (renamed 2024-09): PyTorch models are converted with Google's `litert-torch` into `.tflite` files that run every op on the phone's GPU through [`CompiledModel`](https://ai.google.dev/edge/litert) (ML Drift), e.g. DINOv2 ViT-S/14 at 448² runs in 53.6 ms on a Galaxy S26 GPU ([npubench](npubench/), LiteRT 2.2.0, median of 50 runs, 2026-08).

This repository is the model zoo for that path: **more than 120 converted models**, most with their download, input/output shapes, preprocessing, the conversion script that produced them, and a standalone Android sample app (Kotlin). No MediaPipe and no vendor SDK: the `.tflite` graphs run on `CompiledModel` GPU with every op delegated (no CPU fallback), and the chat models run on LiteRT-LM. The GPU-compatibility rewrites these conversions need are catalogued in [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) and packaged in [`litert_gpu_toolkit/`](litert_gpu_toolkit/).

# Models

| Model | Task | Device | Latency | Download |
| ----- | ---- | ------ | ------- | -------- |
| [YOLO11n](#yolo11n) | Object detection | Pixel 8a | 18+ FPS, live camera | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/yolo11n.tflite) |
| [YOLO26n](#yolo26n) | Object detection |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/yolo26n.tflite) |
| [RF-DETR Nano](#rf-detr-nano) | Object detection (DETR, live camera) | Pixel 8a | ~110 ms/frame (~9 fps) | [🤗 HF](https://huggingface.co/litert-community/RF-DETR-Nano-LiteRT) |
| [RT-DETRv2-S](#rt-detrv2-s) | Object detection (DETR, still image) | Pixel 8a | ~615 ms/frame | [🤗 HF](https://huggingface.co/litert-community/RT-DETRv2-S-LiteRT) |
| [D-FINE-S](#d-fine-s) | Object detection (DETR, still image) |  |  | [🤗 HF](https://huggingface.co/litert-community/D-FINE-S-LiteRT) |
| [SSDLite320 MobileNetV3](#ssdlite320-mobilenetv3) | Object detection | Pixel 8a | ~30 FPS, live camera | [🤗 HF](https://huggingface.co/mlboydaisuke/ssdlite320-mobilenetv3-litert) |
| [YOLO + DeepSORT (OSNet)](#yolo--deepsort-osnet) | Multi-object tracking |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v3/osnet_x0_25.tflite) |
| [MoViNet-A0 (streaming)](#movinet-a0-streaming-kinetics-600) | Video action recognition |  |  | [🤗 HF](https://huggingface.co/litert-community/MoViNet-A0-Stream-LiteRT) |
| [PIDNet-S](#pidnet-s-real-time-cityscapes) | Semantic segmentation (Cityscapes) | Galaxy S26 | 16.20 ms (NPU 5.48) | [🤗 HF](https://huggingface.co/litert-community/PIDNet-S-Cityscapes-LiteRT) |
| [YOLO26n-pose](#yolo26n-pose) | Pose estimation |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/yolo26n_pose.tflite) |
| [RTMPose-s](#rtmpose-s) | Pose estimation (17 keypoints) | Pixel 8a | ~4 ms | [🤗 HF](https://huggingface.co/litert-community/RTMPose-s-LiteRT) |
| [RTMW-m](#rtmw-m-whole-body-133-keypoints) | Whole-body pose (133 keypoints) | Pixel 8a | ~6 ms | [🤗 HF](https://huggingface.co/litert-community/RTMW-m-WholeBody-LiteRT) |
| [RTMPose-Hand](#rtmpose-hand-21-keypoints) | Hand pose (21 keypoints) | Pixel 8a | ~4 ms | [🤗 HF](https://huggingface.co/litert-community/RTMPose-Hand-LiteRT) |
| [RTMPose-Animal](#rtmpose-animal-ap-10k-17-keypoints) | Animal pose (AP-10K) | Pixel 8a | ~5 ms | [🤗 HF](https://huggingface.co/litert-community/RTMPose-Animal-AP10K-LiteRT) |
| [DewarpNet](#dewarpnet) | Document dewarping | Galaxy S26 | 17.64 ms (NPU 4.99) | [🤗 HF](https://huggingface.co/litert-community/DewarpNet-LiteRT) |
| [Ultra-Fast-Lane-Detection](#ultra-fast-lane-detection) | Lane detection | Pixel 8a | ~20 ms | [🤗 HF](https://huggingface.co/litert-community/Ultra-Fast-Lane-Detection-LiteRT) |
| [TwinLiteNet](#twinlitenet) | Drivable area + lanes | Pixel 8a | ~44 ms | [🤗 HF](https://huggingface.co/litert-community/TwinLiteNet-LiteRT) |
| [EDSR (×4)](#edsr-4) | Super-resolution ×4 | Pixel 8a | ~23 ms | [🤗 HF](https://huggingface.co/litert-community/EDSR-x4-LiteRT) |
| [DehazeFormer-MCT](#dehazeformer-mct) | Image dehazing | Pixel 8a | ~255 ms/frame | [🤗 HF](https://huggingface.co/litert-community/DehazeFormer-MCT-LiteRT) |
| [Cloth Segmentation (U²-Net)](#cloth-segmentation-u-net) | Clothing segmentation | Pixel 8a | ~88 ms | [🤗 HF](https://huggingface.co/litert-community/Cloth-Segmentation-U2Net-LiteRT) |
| [U²-Net Portrait](#u-net-portrait) | Portrait sketch | Pixel 8a | ~12 ms | [🤗 HF](https://huggingface.co/litert-community/U2Net-Portrait-Sketch-LiteRT) |
| [Silent-Face (MiniFASNetV2)](#silent-face-minifasnetv2) | Face liveness / anti-spoofing | Pixel 8a | ~5 ms | [🤗 HF](https://huggingface.co/litert-community/Silent-Face-Anti-Spoofing-LiteRT) |
| [6DRepNet](#6drepnet) | Head pose | Galaxy S26 | 8.18 ms (NPU 1.74) | [🤗 HF](https://huggingface.co/litert-community/6DRepNet-HeadPose-LiteRT) |
| [SINet-V2](#sinet-v2) | Camouflaged object detection | Galaxy S26 | 12.39 ms (NPU 3.08) | [🤗 HF](https://huggingface.co/litert-community/SINet-V2-Camouflage-LiteRT) |
| [DM-Count](#dm-count) | Crowd counting |  |  | [🤗 HF](https://huggingface.co/litert-community/DM-Count-Crowd-LiteRT) |
| [YOLACT-ResNet50](#yolact-resnet50) | Instance segmentation | Pixel 8a | ~41 ms | [🤗 HF](https://huggingface.co/litert-community/YOLACT-ResNet50-LiteRT) |
| [MobileSAM](#mobilesam) | Tap-to-segment (SAM) |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/mobilesam_encoder.tflite) |
| [SAM 2.1 (Hiera-Tiny)](#sam-21-hiera-tiny) | Tap-to-segment (SAM 2.1) | Pixel 8a | 610 ms encoder / 76 ms decoder | [🤗 HF](https://huggingface.co/mlboydaisuke/SAM2-hiera-tiny-LiteRT) |
| [EdgeTAM (SAM2)](#edgetam-sam2) | Tap-to-segment (SAM 2, mobile) | Pixel 8a | ~110–220 ms encoder / ~60 ms decoder | [🤗 HF](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT) |
| [EdgeTAM Video](#edgetam-video-sam2-tracking) | Video object tracking (SAM 2 memory) | Pixel 8a | ~0.45 s/frame | [🤗 HF](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT) |
| [RMBG-1.4 (ISNet)](#rmbg-14-isnet) | Background removal |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/rmbg14.tflite) |
| [ormbg](#ormbg-open-apache-20) | Background removal (Apache-2.0) | Pixel 8a | 246 ms (1024², run + readback) | [🤗 HF](https://huggingface.co/litert-community/ormbg-LiteRT) |
| [DIS (IS-Net)](#dis-is-net-general-use) | High-precision cutout | Galaxy S26 | 72.43 ms (NPU 24.21) | [🤗 HF](https://huggingface.co/litert-community/DIS-ISNet-LiteRT) |
| [MODNet](#modnet-trimap-free) | Portrait matting | Pixel 8a | ~79 ms/frame | [🤗 HF](https://huggingface.co/litert-community/MODNet-LiteRT) |
| [LaMa-Dilated](#lama-dilated) | Inpainting |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/lama_dilated.tflite) |
| [MI-GAN](#mi-gan-mobile-inpainting--object-removal) | Inpainting / object removal | Pixel 8a | ~6 ms (512²) | [🤗 HF](https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT) |
| [CLIP ViT-B/32](#clip-vit-b32) | Zero-shot classification |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/clip_image_encoder.tflite) |
| [Places365 ResNet18](#places365-resnet18-scene-recognition) | Scene recognition | Pixel 8a | ~2 ms | [🤗 HF](https://huggingface.co/litert-community/Places365-ResNet18-LiteRT) |
| [DINOv2 ViT-S/14](#dinov2-vit-s14) | Dense features (PCA visualization) | Galaxy S26 | 53.58 ms (NPU 86.00) | [🤗 HF](https://huggingface.co/litert-community/DINOv2-ViT-S14-LiteRT) |
| [DSINE](#dsine) | Surface normal estimation |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/dsine.tflite) |
| [Parakeet (FastConformer-CTC)](#parakeet-fastconformer-ctc) | Speech recognition | Pixel 8a | ~0.4 s per 16 s window | [scripts](parakeet/) |
| [Whisper-tiny](#whisper-tiny) | Speech recognition |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/whisper_encoder.tflite) |
| [wav2vec2-CTC](#wav2vec2-ctc-fully-gpu-single-pass) | Speech recognition (CTC, single pass) | Pixel 8a | ~22 ms per 10 s clip | [scripts](asr/) |
| [Kokoro-82M](#kokoro-82m) | Text-to-speech (EN / JA) | Pixel 8a (CPU) | RTF 0.60 | [🤗 HF](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_fp16.onnx) |
| [Matcha-TTS](#matcha-tts) | Text-to-speech (FFT-free) | Pixel 8a | RTF ~0.8 | [🤗 HF](https://huggingface.co/litert-community/Matcha-TTS) |
| [Dia2-1B](#dia2-1b-dialogue) | Dialogue text-to-speech | Pixel 8a (CPU) | ~190 s per 4 s utterance | [scripts](dia2/) |
| [VibeVoice-Realtime-0.5B](#vibevoice-realtime-05b) | Streaming text-to-speech |  |  | [scripts](vibevoice/) |
| [Pocket TTS (Kyutai)](#pocket-tts-kyutai) | Text-to-speech (flow-matching LM, GPU) | Pixel 8a | RTF ~1.0 | [🤗 HF](https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT) |
| [KittenTTS nano 0.8](#kittentts-nano-08-dynamic-length) | Text-to-speech (dynamic length) |  |  | [scripts](kittentts/) |
| [Inflect-Nano-v2](#inflect-nano-v2-dynamic-length-exact-streaming) | Text-to-speech (exact streaming) | Mac | 25–32 ms first chunk | [scripts](inflect/) |
| [Sopro v2 turbo](#sopro-v2-turbo-zero-shot-voice-cloning) | Text-to-speech (zero-shot voice cloning, EN / PT / FR / DE) | Galaxy S26 GPU (acoustic + encoders) + CPU (AR, vocoder); Pixel 8a pending | TTFA 2.07 s, RTF 0.41 (S26, release) | [🤗 HF](https://huggingface.co/litert-community/sopro-v2-turbo) |
| [Audio8-TTS-Preview-0.6b](audio8_tts/) | Text-to-speech (zero-shot voice cloning, 11 languages) | Galaxy S26 (CPU) | RTF 1.12 on screen, 1.42–1.50 in the device check (2026-10-10) | [🤗 HF](https://huggingface.co/litert-community/Audio8-TTS-Preview-0.6b) |
| [Ming-3.0-tts-0.5B](ming3tts/) | Text-to-speech (7 languages, 44.1 kHz, built-in voices) | Galaxy S26 (GPU + NPU) | 8.9 s of speech in 9.6 s (0.93× real time), first audio after 1.87 s; 1.35× real time with every graph on the NPU, an option in the app (2026-10-27) | [🤗 HF](https://huggingface.co/litert-community/Ming-3.0-tts-0.5B) |
| [tiny-voca](#tiny-voca) | Text-to-speech (English, two voices, 24 kHz) | Snapdragon Galaxy S26 (CPU) | 148.4 ms per call, which speaks up to 16.4 s (8 threads) | [🤗 HF](https://huggingface.co/litert-community/tiny-voca) |
| [SmolVLM-256M](#smolvlm-256m) | Vision-language model |  |  | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/smolvlm_vision.tflite) |
| [SmolVLA](#smolvla-lerobotsmolvla_base) | Vision-language-action robot policy | Galaxy S26 | 207 ms per 50-step action chunk (GPU) | [scripts](smolvla/) |
| [RWKV-7 World 0.1B](#rwkv-7-world-01b) | Text generation (RNN LM, whole forward on GPU) | Pixel 8a | ~18 ms/token | [🤗 HF](https://huggingface.co/litert-community/RWKV-7-World-0.1B-LiteRT) |
| [Whisper + SmolLM2 + Kokoro](#whisper--smollm2--kokoro-pipeline) | Voice assistant pipeline | Pixel 8a | ~5 s per turn, end-to-end | [module](voiceassistant/) |
| [DAC 16kHz](#dac-16khz) | Neural audio codec | Pixel 8a | RTF ≈ 0.82 | [🤗 HF](https://huggingface.co/mlboydaisuke/DAC-16kHz-LiteRT) |
| [Mimi (Kyutai)](#mimi-kyutai-2024) | Neural audio codec (streaming) | Pixel 8a | RTF ≈ 0.35 | [🤗 HF](https://huggingface.co/litert-community/Mimi) |
| [wav2vec2 Keyword Spotting](#wav2vec2-keyword-spotting) | Keyword spotting | Pixel 8a | ~19 ms per 1 s clip | [🤗 HF](https://huggingface.co/litert-community/wav2vec2-keyword-spotting) |
| [PANNs CNN14](#panns-cnn14-audio-tagging) | Audio tagging (AudioSet) | Pixel 8a | ~0.22 s per 10 s clip | [🤗 HF](https://huggingface.co/litert-community) |
| [CREPE](#crepe) | Pitch detection | Pixel 8a | ~75 ms/frame | [🤗 HF](https://huggingface.co/litert-community) |
| [TIGER-DnR](#tiger-dnr-dialog--effects--music) | Audio source separation | Pixel 8a | ~4.5 s per 12.06 s chunk per stem | [🤗 HF](https://huggingface.co/litert-community) |
| [pyannote 3.1 stack](#pyannote-31-stack-segmentation--wespeaker) | Speaker diarization | Pixel 8a | ~1.2 ms per embedding window | [🤗 HF](https://huggingface.co/litert-community) |
| [Nemotron-3-Diarization](#nemotron-3-diarization-streaming-sortformer-8-speakers) | Speaker diarization (streaming, up to 8 speakers) | Galaxy S26 | 171 ms per 0.72 s step (RTF 0.24, FP32) | [🤗 HF](https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT) |
| [CMGAN](#cmgan-noise-suppression) | Speech enhancement | Pixel 8a | ~20 ms per 2 s chunk | [🤗 HF](https://huggingface.co/litert-community) |
| [RE-USE](#re-use-universal-speech-restoration) | Speech restoration (noise, reverb, clipping, band limit, codec) | Galaxy S26 | 2.448 s per second of audio (GPU) | [🤗 HF](https://huggingface.co/litert-community/NVIDIA-NemotronLabs-RE-USE-LiteRT) |
| [RE-USE-laughter](#re-use-universal-speech-restoration) | Speech restoration that keeps laughter (RE-USE's laughter-preserving weights) | Galaxy S26 | 2.384 s per second of audio (GPU) | [🤗 HF](https://huggingface.co/litert-community/NVIDIA-NemotronLabs-RE-USE-laughter-LiteRT) |
| [Basic Pitch](#basic-pitch-audio-to-midi) | Music transcription (audio → MIDI) | Pixel 8a | ~4.4 ms per 2 s window | [🤗 HF](https://huggingface.co/litert-community) |
| [XFeat](#xfeat-local-features) | Image matching (local features) | Pixel 8a | ~0.4 ms per 640×480 image | [🤗 HF](https://huggingface.co/litert-community) |
| [CLIPSeg](#clipseg) | Text-prompted segmentation | Pixel 8a | ~8.7 ms text + ~8.2 ms vision | [🤗 HF](https://huggingface.co/litert-community) |
| [RAM++](#ram-recognize-anything-plus) | Image tagging (open vocabulary) | Pixel 8a | ~2 s per photo | [🤗 HF](https://huggingface.co/litert-community) |
| [NIMA](#nima-neural-image-assessment) | Image quality assessment | Pixel 8a | ~173 ms | [🤗 HF](https://huggingface.co/litert-community) |
| [Vision-RWKV (VRWKV-S)](#vision-rwkv-vrwkv-s) | Image classification | Pixel 8a | ~28 ms | [🤗 HF](https://huggingface.co/litert-community/Vision-RWKV-S-LiteRT) |
| [PlantNet-300K](#plantnet-300k-1081-plant-species) | Fine-grained classification (plants) | Galaxy S26 | 3.34 ms (NPU 0.89) | [🤗 HF](https://huggingface.co/litert-community/PlantNet-300K-ResNet18-LiteRT) |
| [3DDFA_V2](#3ddfa_v2-3d-face-alignment) | 3D face alignment |  |  | [🤗 HF](https://huggingface.co/litert-community) |
| [BiSeNet](#bisenet-face-parsing) | Face parsing | Galaxy S26 | 25.05 ms (NPU 7.01) | [🤗 HF](https://huggingface.co/litert-community/BiSeNet-Face-Parsing-LiteRT) |
| [HSEmotion](#hsemotion-facial-emotion-recognition) | Facial emotion recognition | Pixel 8a | ~2 ms | [🤗 HF](https://huggingface.co/litert-community/HSEmotion-B0-LiteRT) |
| [PP-OCRv5](#pp-ocrv5) | OCR | Pixel 8a | ~9 ms detector + ~9 ms recognizer | [🤗 HF](https://huggingface.co/litert-community/PP-OCRv5-LiteRT) |
| [Real-ESRGAN x4v3](#real-esrgan-x4v3) | Super-resolution ×4 | Galaxy S26 | 12.30 ms (NPU 3.29) | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/real_esrgan_x4v3.tflite) |
| [GFPGAN v1.4](#gfpgan-v14-blind-face-restoration) | Blind face restoration |  |  | [🤗 HF](https://huggingface.co/litert-community/GFPGAN-v1.4-LiteRT) |
| [Bonsai Image 4B](bonsai_image/) | Text-to-image (ternary DiT, CPU) | Galaxy S26 (CPU) | 23.5 s per 256×256 image (app, 4 steps, 2026-10-09) | [🤗 HF](https://huggingface.co/litert-community/Bonsai-Image-ternary-4B) |
| [iris-3b Turbo](#iris-3b-turbo) | Text-to-image (pixel-space DiT, GPU) | Galaxy S26 | 212.6 s per 768×768 image (app, 4 steps, first image after the install, 2026-10-21) | [🤗 HF](https://huggingface.co/litert-community/iris-3b-Turbo-LiteRT) |
| [Idol](#idol-speridlabsidol--idol-turbo) | Image to 3D Gaussian splat (GPU; background removal on the CPU) | Galaxy S26 | 158 s per photo (app, 5 steps, 65,536 Gaussians, first photo after start on a cool phone; 329–351 s on a phone already warm; the first release's 262,144-Gaussian form, also in the repo: 267 s, 2026-11-10) | [🤗 HF](https://huggingface.co/litert-community/Idol) |
| [MoGe-2 ViT-S](#moge-2-vit-s) | Monocular geometry (points, normals, depth) | Pixel 8a | ~522 ms | [GitHub](https://github.com/john-rocky/LiteRT-Models/releases/download/v3/moge.tflite) |
| [Depth Anything 3 Small](#depth-anything-3-vit-s-small) | Monocular depth | Pixel 8a | ~1.8 s/image | [🤗 HF](https://huggingface.co/mlboydaisuke/Depth-Anything-3-Small-LiteRT) |
| [Metric3D v2 ViT-S](#metric3d-v2-vit-s) | Metric depth | Pixel 8a | ~44 ms | [🤗 HF](https://huggingface.co/mlboydaisuke/Metric3D-v2-LiteRT) |
| [TIPSv2-B/14 DPT](#tipsv2-b14-dpt-depth-normals-segmentation) | Depth + normals + segmentation | Pixel 8a | ~0.9 s/image | [🤗 HF](https://huggingface.co/litert-community/TIPSv2-B14-DPT-LiteRT) |
| [YuNet](#yunet) | Face detection | Pixel 8a | ~4 ms (640²) | [🤗 HF](https://huggingface.co/litert-community/YuNet-Face-LiteRT) |
| [RTMPose-Face](#rtmpose-face-wflw-98-point-face-alignment) | Face alignment (98 keypoints) | Pixel 8a | ~4 ms | [🤗 HF](https://huggingface.co/litert-community/RTMPose-Face-WFLW-LiteRT) |
| [L2CS-Net](#l2cs-net) | Gaze estimation | Pixel 8a | ~3 ms | [🤗 HF](https://huggingface.co/litert-community/L2CS-Gaze360-LiteRT) |
| [UniSal](#unisal) | Saliency prediction | Pixel 8a | ~3 ms (256²) | [🤗 HF](https://huggingface.co/litert-community/UniSal-Saliency-LiteRT) |
| [M-LSD-tiny](#m-lsd-tiny) | Line detection | Pixel 8a | ~2 ms | [🤗 HF](https://huggingface.co/litert-community/M-LSD-tiny-LiteRT) |
| [Fast Neural Style](#fast-neural-style-4-styles) | Style transfer (4 styles) | Pixel 8a | ~9 ms (256²) | [🤗 HF](https://huggingface.co/litert-community/Fast-Neural-Style-LiteRT) |
| [CPGA-Net](#cpga-net) | Low-light enhancement | Pixel 8a | ~2 ms (256²) | [🤗 HF](https://huggingface.co/litert-community/CPGA-Net-LowLight-LiteRT) |
| [NAFNet](#nafnet-deblur) | Deblur / denoise | Pixel 8a | ~42 ms (256²) | [🤗 HF](https://huggingface.co/litert-community/NAFNet-GoPro-width32-LiteRT) |
| [hs-embed-1](hs_embed_search/) | Offline document search | Galaxy S26 (CPU) | 12.53 ms per query embedding, 1.47 ms to rank 30 documents (one search) | [🤗 HF](https://huggingface.co/litert-community/hs-embed-1) |
| [Qwen3-Embedding-0.6B](#qwen3-embedding-06b) | Text embedding (RAG) | Pixel 8a | ~390 ms per embedding | [🤗 HF](https://huggingface.co/litert-community/Qwen3-Embedding-0.6B-LiteRT) |
| [Qwen3-Reranker-0.6B](#qwen3-reranker-06b) | Text reranking (RAG) |  |  | [🤗 HF](https://huggingface.co/litert-community/Qwen3-Reranker-0.6B-LiteRT) |
| [Laya Multilingual](#laya-multilingual-typed-text-decisions) | Text classification / triage with request-time questions (EN / JA) | Galaxy S26 | 51 ms per question (GPU), 36 ms (NPU) | [🤗 HF](https://huggingface.co/litert-community/Laya-Multilingual-LiteRT) |
| [Laya English + typed-decisions](#laya-multilingual-typed-text-decisions) | English text classification / typed decisions with request-time questions (ModernBERT-large) | Galaxy S26 | 123 ms per question (GPU), 66 ms (NPU) | [🤗 HF](https://huggingface.co/litert-community/Laya-English-LiteRT) |
| [Julia-1](#julia-1-typed-decisions) | Typed decisions: choice / score / yes-no questions about a text (EN) | Galaxy S26 | 82 ms per question (GPU FP32) | [🤗 HF](https://huggingface.co/litert-community/Julia-1-LiteRT) |
| [Open Decision (DeBERTa-v3-large)](#open-decision-deberta-v3-large-typed-decisions) | Typed decisions: choice / score / yes-no questions about a text (EN), one forward pass per request | Galaxy S26 | 697 ms per 512-token request (GPU FP32, 3 questions) | [🤗 HF](https://huggingface.co/litert-community/Open-Decision-DeBERTa-v3-Large-LiteRT) |
| [ModernBERT-Ja-310M Decision](#modernbert-ja-310m-decision-japanese-cross-encoder-typed-decisions) | Japanese typed decisions: choice / score / yes-no questions about a text, one graph call per candidate | Galaxy S26 | 229 ms per 256-token pair (GPU FP32), 42 ms (NPU) | [🤗 HF](https://huggingface.co/mlboydaisuke/ModernBERT-Ja-310M-Decision-LiteRT) |
| [GLiClass-Edge v3.0](#gliclass-edge-v30-zero-shot-text-classification) | Zero-shot text classification (EN): up to 25 labels scored in one forward pass, single- or multi-label | Galaxy S26 | 5.8 ms per request at 128 tokens, 8.3 ms at 256 (GPU FP32) | [🤗 HF](https://huggingface.co/litert-community/GLiClass-Edge-v3.0-LiteRT) |
| [Kev-0.8B](#kev-08b-typed-decisions) | Typed decisions: choice / score / yes-no questions about a text or JSON state, calibrated probabilities (EN) | Galaxy S26 | 102 ms per question at the 128-token window, a 3-question request in 367 ms (GPU); 66 ms and 298 ms (NPU) | [🤗 HF](https://huggingface.co/litert-community/Kev-0.8B-LiteRT) |
| [d1-omni-600M](#d1-omni-600m-typed-decisions-about-text-photos-and-speech) | Typed decisions: yes-no / choice / score questions about a voice note, a photo or a text, a probability for every option | Galaxy S26 | an 8.3 s voice note and 1 question in 153 ms, a photo and 1 question in 211 ms, a text and 2 questions in 96 ms (sample app, GPU; decision graphs at FP32) | [🤗 HF](https://huggingface.co/litert-community/d1-omni-600M-LiteRT) |
| [d1-2B](#d1-2b-typed-reads-and-decisions-about-text-json-and-photos) | Typed reads and decisions: dates, numbers and texts read out of a text, a JSON record or a photo with their span and P(found), next to yes-no / choice / score / range / box questions, up to 16 questions in one forward pass | Galaxy S26, Pixel 11 Pro | one decision-graph call for up to 256 tokens in 645.7 ms (Galaxy S26, per-length file) and 1,047.0 ms (Pixel 11 Pro, timed on a file of the seven length graphs), GPU FP32 | [🤗 HF](https://huggingface.co/litert-community/d1-2B-LiteRT) |
| [d1-Omni-2B](#d1-omni-2b-typed-reads-and-decisions-about-recordings-text-and-photos) | Typed reads and decisions about recordings, text and photos, with written or spoken questions: yes-no / choice / score / range / box questions, and dates, numbers and texts read out of a text with their span and P(found), up to 16 questions in one forward pass, without a transcript | Galaxy S26, Pixel 11 Pro | one question in 67.0 ms (Galaxy S26, NPU) and 733.6 ms (Pixel 11 Pro, GPU FP32); a 10 s clip and 1 question in 131.6 ms (audio encoder on the GPU, decision graph on the NPU) and 1,111.9 ms (one call per graph) | [🤗 HF](https://huggingface.co/litert-community/d1-Omni-2B-LiteRT) |
| [d1-3B](#d1-3b-typed-decisions-desktop) | Typed decisions: yes-no / choice / score questions about a text, a JSON value or a photo, a probability for every option | Apple M4 Max (Mac, Metal float32) | 3 questions in 153.9 ms, a photo and 1 question in 389.3 ms | [🤗 HF](https://huggingface.co/litert-community/d1-3B-LiteRT) |
| [clef-flash](#clef-flash-typed-decisions-desktop) | Typed decisions: yes-no / choice / score questions about a text, a JSON value or a photo, every question answered at once with a probability for every option | Apple M4 Max (Mac, Metal float32) | a 236-token request in 360.7 ms, a 1,007-token request in 1,346.9 ms, a request with one photo (448 px tile, 688 tokens) in 1,493.8 ms | [🤗 HF](https://huggingface.co/litert-community/clef-flash-LiteRT) |
| [Phocinae-Largha-150M](#phocinae-largha-150m-typed-decisions) | Typed decisions: choice / score / yes-no questions about a text, calibrated probabilities (EN / ZH) | Galaxy S26 | 19.8 ms per question at 384 tokens (NPU), 22.9 ms (GPU FP16); a 3-question request in 114 ms (NPU, the editor) | [🤗 HF](https://huggingface.co/litert-community/Phocinae-Largha-150M-LiteRT) |
| [Timestral-209M](timestral/) | Time-series forecasting: 21 quantiles for up to 1,024 steps of your own series (univariate, context up to 8,192 steps); weights: Mistral AI Modified MIT License (condition 2: no rights if the company's or employer's monthly revenue exceeds $20 million) | Galaxy S26 | 21.1 ms per forecast (NPU), 30.8 ms (GPU FP16), 57.5 ms (CPU int8, 4 threads): a 120-value series, 300-step horizon, median of 10 forecasts in the sample app's debug build | [🤗 HF](https://huggingface.co/mlboydaisuke/Timestral-209M-LiteRT) |
| [t0-gamma](t0gamma/) | Time-series forecasting: the next 64 steps at 21 quantiles from the last 512 values of one series; an Android sample app draws the median and the 10–90 % band and can hide the last 64 values to compare | Pixel 11 Pro (CPU, 4 threads) |  | [🤗 HF](https://huggingface.co/litert-community/t0-gamma) |
| [WeVisOne-VL-2B](wevisone/) | Cut out what you name in a photo (alpha matte, transparent PNG), plus detection, pointing, counting and reading text, from one 2B vision-language model | Galaxy S26 | 4.7 s (a 640 × 480 picture) and 5.8 s (a 3000 × 2029 photo) from the picture and words to the cut-out (GPU) | [🤗 HF](https://huggingface.co/litert-community/WeVisOne-VL-2B) |
| [Falcon3-3B-Instruct](#falcon3-3b-instruct) | LLM chat (LiteRT-LM) | iPhone 17 Pro | ~27 tok/s | [🤗 HF](https://huggingface.co/mlboydaisuke/Falcon3-3B-Instruct-LiteRT) |
| [Llama-3.2-3B-Instruct](#llama-32-3b-instruct) | LLM chat (LiteRT-LM) | iPhone 17 Pro | ~18.5 tok/s | [🤗 HF](https://huggingface.co/mlboydaisuke/Llama-3.2-3B-Instruct-LiteRT) |
| [Ministral-3-3B-Instruct-2512](#ministral-3-3b-instruct-2512) | LLM chat (LiteRT-LM) | iPhone 17 Pro | ~17.6 tok/s | [🤗 HF](https://huggingface.co/mlboydaisuke/Ministral-3-3B-Instruct-2512-LiteRT) |
| [SmolLM3-3B](#smollm3-3b) | LLM chat (LiteRT-LM) | iPhone 17 Pro | ~22.5 tok/s | [🤗 HF](https://huggingface.co/mlboydaisuke/SmolLM3-3B-LiteRT) |
| [Qwen3.8-27B](#qwen38-27b-mac-chat-app) | LLM chat (LiteRT-LM), a 27B model in a Mac app ([litertlm-chat-mac](litertlm-chat-mac/)) | Apple M4 Max (Mac, GPU) | ~18.4 tok/s | [🤗 HF](https://huggingface.co/litert-community/Qwen3.8-27B) |
| [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b-mac-coding-agent) | Coding agent (LiteRT-LM): fixes a Python project's failing tests on a Mac ([minicpm5-agent-mac](minicpm5-agent-mac/)) | Apple M4 Max (Mac, GPU) |  | [🤗 HF](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-16k-LiteRT) |
| [Inkling-2-Mini](#inkling-2-mini-mac-photo-questions) | Vision-language (LiteRT-LM): answers a question about a photo on a Mac ([inkling-photo-mac](inkling-photo-mac/)) | Apple M4 Max (Mac, GPU) |  | [🤗 HF](https://huggingface.co/litert-community/Inkling-2-Mini) |
| [Qwen4-35B-A3B](#qwen4-35b-a3b-mac-downloads-agent) | Local agent (LiteRT-LM): the model tidies a copy of a Downloads folder on a Mac, renaming receipt images by date and shop and listing them in expenses.csv ([qwen4-agent](qwen4-agent/)) | Apple M4 Max (Mac, GPU) |  | [🤗 HF](https://huggingface.co/litert-community/Qwen4-35B-A3B) |
| [Qwen4-35B-A3B](#qwen4-35b-a3b-mac-screenshot-finder) | Image search (LiteRT-LM): the model looks at a folder of screenshots in one prompt and names the one that answers a question, with the detail it asked for ([qwen4-screenshots](qwen4-screenshots/)) | Apple M4 Max (Mac, GPU) |  | [🤗 HF](https://huggingface.co/litert-community/Qwen4-35B-A3B) |
| [Hy-MT3-1.8B](#hy-mt3-18b) | Translation (LiteRT-LM) | Snapdragon Galaxy S26 (GPU) | 26.27–26.82 tok/s decode after a 1,024-token prefill | [🤗 HF](https://huggingface.co/litert-community/Hy-MT3-1.8B) |
| [Qwen3-ASR-1.7B](asr_litertlm/) | Speech recognition, 30 languages (LiteRT-LM) | Galaxy S26 (CPU) | 2.49 s for a 6.4 s clip (RTF 0.39) | [🤗 HF](https://huggingface.co/litert-community/Qwen3-ASR-1.7B) |
| [Qwen3-ASR-1.7B-15s](asr_litertlm/) | Speech recognition, 30 languages, the same weights with a 15 s encoder window (LiteRT-LM) | Galaxy S26 (CPU) | 1.79 s for a 6.4 s clip (RTF 0.28) | [🤗 HF](https://huggingface.co/litert-community/Qwen3-ASR-1.7B) |
| [Fun-ASR-Nano-2512](asr_litertlm/) | Speech recognition, zh / en / ja (LiteRT-LM) | Galaxy S26 (CPU) | 1.19 s for a 6.4 s clip (RTF 0.19) | [🤗 HF](https://huggingface.co/litert-community/Fun-ASR-Nano-2512) |
| [Confucius4-R2T2](asr_litertlm/) | Speech recognition, zh / en, a Qwen3-ASR-1.7B fine-tune (LiteRT-LM) | Galaxy S26 (CPU) | 2.59 s for a 6.4 s clip (RTF 0.40) | [🤗 HF](https://huggingface.co/mlboydaisuke/Confucius4-R2T2-LiteRT) |

Latency is the figure each model's section below records, on the device named; blank means this repository records no measurement. **Galaxy S26** rows (Snapdragon 8 Elite Gen 5) come from [npubench](npubench/): LiteRT 2.2.0 `CompiledModel` GPU, median of 50 runs after warm-up, `run()` plus output readback, thermal status NONE, 2026-08; the value in parentheses is the same phone's Hexagon NPU. 50 models were measured that way — see [Snapdragon NPU](#snapdragon-npu-hexagon). The Galaxy S26 (CPU) rows dated 2026-10 (Qwen3-ASR-1.7B, Fun-ASR-Nano-2512, Confucius4-R2T2, Bonsai Image 4B, Audio8-TTS-Preview-0.6b), the Galaxy S26 GPU rows of iris-3b Turbo and Idol, and the Galaxy S26 GPU + NPU row of Ming-3.0-tts-0.5B are instead the sample apps' own device checks on the same phone, as their sections say. The hs-embed-1 row is one search in its sample app (LiteRT 2.3.0, CPU, 2026-12-02). **Pixel 8a** (Tensor G3, Mali GPU, fp16) figures marked `~` come from each model's conversion notes; per [docs § Latency figures](docs/LITERT_CONVERSION_GUIDE.md#latency-figures-time-run--readback), figures recorded before 2026-08 may time only the asynchronous `run()` call (ormbg's earlier "~10 ms" re-measured at 246 ms with the readback). Camera FPS, RTF, tok/s and per-turn figures are end-to-end app measurements. The tiny-voca row (one call of `tiny-voca_fp32.tflite` through LiteRT 2.3.0's C API on the CPU) and the Hy-MT3-1.8B row (LiteRT-LM 0.20.0's Python API on the GPU) were measured outside their sample apps on 2026-11-30. The Model column links to the full entry: I/O shapes, preprocessing, license, conversion script and sample app.

# How to use

1. Download the `.tflite` model from the GitHub Release link below.
2. Place it in your app's `assets/` directory.
3. Use the `CompiledModel` API with `Accelerator.GPU` to load and run inference.

```kotlin
val options = CompiledModel.Options(Accelerator.GPU)
val model = CompiledModel.create(context.assets, "model.tflite", options, null)
val inputBuffers = model.createInputBuffers()

// Write input data
inputBuffers[0].writeFloat(floatArray)

// Run inference
val outputBuffers = model.run(inputBuffers)
val result = outputBuffers[0].readFloat()
```

**Dependency** (build.gradle.kts):
```kotlin
implementation("com.google.ai.edge.litert:litert:2.1.3")
```

## Shared components

Utilities that recur across the sample apps live as canonical sources in
[`common/`](common/README.md) (Kotlin: `CompiledModelRunner`, `ImageTensor`,
`RealtimeCameraPipeline`, `AudioCapture`, `MathOps`). Each app keeps a vendored
copy so it stays standalone; `python tools/sync_common.py --check` keeps the
copies identical to the canonical.

On the conversion side, the GPU-compatibility patches (fp16-safe norms,
zero-stuff ConvTranspose, zero-pad MaxPool, GELU rewrites, …) are packaged in
[`litert_gpu_toolkit/`](docs/LITERT_CONVERSION_GUIDE.md#litert_gpu_toolkit--canonical-patch-catalog)
— import them instead of re-implementing per script.

# Object Detection

### YOLO11n

YOLO11: Ultralytics latest YOLO with improved backbone and neck architecture. Pure CNN — runs at **18+ FPS** on Pixel 8a GPU via CompiledModel.

Converted from SavedModel to eliminate GPU-incompatible ops (PACK/SPLIT).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [yolo11n.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/yolo11n.tflite) | 10 MB | Float32 [1, 384, 384, 3] NHWC | Float32 [1, 84, 3024] | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | [yolo/](yolo/) |

**Output format**: `[1, 84, N]` — 84 = 4 bbox (cx, cy, w, h normalized 0-1) + 80 COCO class scores (sigmoid). Requires NMS post-processing.

**Preprocessing**: RGB normalized to 0-1 (divide by 255). No ImageNet mean/std.

### YOLO26n

YOLO26: Edge-first vision AI with NMS-free end-to-end detection. Up to 43% faster CPU inference vs YOLO11 with DFL removal and ProgLoss.

Original model outputs `[1, 300, 6]` (NMS-free with top-k), but top-k uses GPU-incompatible ops (TOPK_V2, GATHER). Reconverted with top-k removed — raw output matches YOLO11 format.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [yolo26n.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/yolo26n.tflite) | 9.3 MB | Float32 [1, 384, 384, 3] NHWC | Float32 [1, 84, 3024] | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | [yolo/](yolo/) |

**Output format**: Same as YOLO11n — `[1, 84, N]` with NMS post-processing in app. Bbox coords are normalized 0-1.

**Preprocessing**: RGB normalized to 0-1 (divide by 255). No ImageNet mean/std.

### RF-DETR Nano

RF-DETR (Roboflow 2025, an LW-DETR derivative): a **transformer** detector (windowed DINOv2 backbone +
deformable-attention DETR decoder) running **fully on CompiledModel GPU** — the first transformer/DETR
detector in this zoo to do so. Converted with **litert-torch** + a **2-graph split** (the two-stage
query selection `TOPK`/`GATHER` runs on the host between the graphs) + **SafeLayerNorm** (the projector
and decoder LayerNorms overflow Mali fp16). Device-verified on Pixel 8a: both graphs fully `LITERT_CL`
(Graph A `1381/1381`, Graph B `404/404`); runs **live camera at ~9 fps (~110 ms/frame)** — a transformer
detector entirely on the GPU — and reproduces the PyTorch detections at IoU 0.98–0.99.

| Model | Size (fp16) | Input | Outputs | Original Project | License | Sample App |
| ----- | ----------- | ----- | ------- | ---------------- | ------- | ---------- |
| RF-DETR-Nano (Graph A + Graph B) | 48.6 MB + 7.6 MB | Float32 [1, 3, 384, 384] NCHW | enc_class[1,576,91] / enc_coord[1,576,4] / memory[1,576,256] → boxes[1,300,4] / logits[1,300,91] | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | [Apache-2.0](https://github.com/roboflow/rf-detr/blob/develop/LICENSE) | [rfdetr/](rfdetr/) |

**Output format**: Graph B gives `boxes` (cxcywh, normalized 0-1) + `logits` (91 = COCO id space). Host
applies sigmoid + score threshold + cxcywh→xyxy + per-class NMS.

**Preprocessing**: square resize to 384×384, RGB, ImageNet mean/std normalization. See
[litert-community/RF-DETR-Nano-LiteRT](https://huggingface.co/litert-community/RF-DETR-Nano-LiteRT).

### RT-DETRv2-S

RT-DETRv2 (Baidu 2024, `PekingU/rtdetr_v2_r18vd`): a real-time **transformer** detector (ResNet18-vd
backbone + hybrid AIFI/CCFM encoder + plain deformable-attention DETR decoder) running **fully on
CompiledModel GPU**. Converted with **litert-torch** + a **2-graph split** (two-stage `TOPK`/`GATHER` on
the host). The on-device blocker here was **not** an fp16 wall but a Mali bug where a 3D *token* tensor
`[1,N,256]` that fans out inside the graph is silently corrupted — fixed by emitting only the two clean
leaves (`enc_class` + `memory_raw`) and moving the per-token tail (`enc_output` + box head) to the host
on the 300 selected tokens (exact, since per-token ops commute with gather). Device-verified on Pixel 8a:
both graphs fully `LITERT_CL` (Graph B `704/704`); reproduces the PyTorch detections at IoU 0.98–1.00
(COCO val giraffe 7/7, cats 6/6). **Still-image** demo — RT-DETR's 8400-token / 80×80 deformable decoder
is ~350 ms of GPU compute (GATHER-free tent-matmul), so ~615 ms/frame, not real-time.

| Model | Size (fp16) | Input | Outputs | Original Project | License | Sample App |
| ----- | ----------- | ----- | ------- | ---------------- | ------- | ---------- |
| RT-DETRv2-S (Graph A + Graph B) | 33.8 MB + 7.7 MB | Float32 [1, 3, 640, 640] NCHW | enc_class[1,8400,80] / memory_raw[1,8400,256] → boxes[1,300,4] / logits[1,300,80] | [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) | [Apache-2.0](https://github.com/lyuwenyu/RT-DETR/blob/main/LICENSE) | [rtdetr/](rtdetr/) |

**Output format**: Graph B gives `boxes` (cxcywh, normalized 0-1) + `logits` (80 = contiguous COCO id
0–79). Host applies sigmoid + score threshold + cxcywh→xyxy + light NMS.

**Preprocessing**: square resize to 640×640, RGB, [0,1] rescale only (no ImageNet normalization). See
[litert-community/RT-DETRv2-S-LiteRT](https://huggingface.co/litert-community/RT-DETRv2-S-LiteRT).

### D-FINE-S

D-FINE (USTC 2024, `ustc-community/dfine-small-coco`) — the **SOTA real-time DETR** — running **fully on
CompiledModel GPU**. HGNetV2 backbone + hybrid AIFI/CCFM encoder + an **FDR** (Fine-grained Distribution
Refinement) decoder. Converted with **litert-torch** + the same **2-graph split** as RT-DETRv2 (host topk +
per-token tail). D-FINE was previously **parked** as a "FDR decoder fp16 wall" — but that was a misdiagnosis:
the real cause was the same Mali 3D-token fan-out bug (the raw `memory` output was silently garbage), and
with clean memory the FDR decoder is perfect. Device-verified on Pixel 8a: Graph A `511/511` + Graph B
`850/850` LITERT_CL, real-image detections at IoU 0.99–1.00 (still-image; deformable decoder GPU-compute-bound).

| Model | Size (fp16) | Input | Outputs | Original Project | License | Sample App |
| ----- | ----------- | ----- | ------- | ---------------- | ------- | ---------- |
| D-FINE-S (Graph A + Graph B) | 13.0 MB + 8.8 MB | Float32 [1, 3, 640, 640] NCHW | enc_class[1,8400,80] / memory_raw[1,8400,256] → boxes[1,300,4] / logits[1,300,80] | [Peterande/D-FINE](https://github.com/Peterande/D-FINE) | [Apache-2.0](https://github.com/Peterande/D-FINE/blob/master/LICENSE) | [dfine/](dfine/) |

**Output format**: Graph B gives `boxes` (cxcywh, normalized 0-1) + `logits` (80 = contiguous COCO id
0–79). Host applies sigmoid + score threshold + cxcywh→xyxy + light NMS.

**Preprocessing**: square resize to 640×640, RGB, [0,1] rescale only (no ImageNet normalization). See
[litert-community/D-FINE-S-LiteRT](https://huggingface.co/litert-community/D-FINE-S-LiteRT).

### SSDLite320 MobileNetV3

Lightweight (**0.59 GMACs**) single-shot detector — torchvision's SSDLite320-MobileNetV3-Large. **BSD-3** (permissive, unlike the AGPL YOLO family) and converts **patch-free** through litert-torch, the clean path for official LiteRT samples.

The model's built-in postprocess (DefaultBoxGenerator + NMS) lowers to GPU-incompatible `GATHER_ND`/`TOPK`/`>4D`, so the export taps each feature level's **raw 4D head conv outputs** (NCHW) and moves anchor decode + multiclass NMS to Kotlin — no model-internal op rewrite (same technique as the YOLOX raw-head / U²-Net `d0` samples). Keeping **NCHW** I/O (no `to_channel_last_io`) also avoids the channel-last × MobileNetV3 SqueezeExcitation `GATHER_ND` blow-up, so it converts stock-clean.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [HF: mlboydaisuke/ssdlite320-mobilenetv3-litert](https://huggingface.co/mlboydaisuke/ssdlite320-mobilenetv3-litert) (or [reproduce](ssdlite/scripts/convert_ssdlite.py)) | 7.2 MB FP16 | Float32 [1, 3, 320, 320] NCHW | 12× raw head: cls `[1, 546, H, W]` + box `[1, 24, H, W]` per level (H = 20,10,5,3,2,1) | [pytorch/vision](https://github.com/pytorch/vision) | [BSD-3](https://github.com/pytorch/vision/blob/main/LICENSE) | [ssdlite/](ssdlite/) |

**Output format**: 6 feature levels × {classification, box regression}. 6 anchors/location, 91 classes (COCO 90 + background). Decode in Kotlin mirrors torchvision `SSD.postprocess_detections` + `BoxCoder(10,10,5,5)`: softmax → best non-background class → threshold → default-box decode → per-class NMS. Verified **298/300 boxes @ IoU 0.99** vs stock torchvision on the FP16 tflite.

**Preprocessing**: RGB, NCHW, normalized `pixel/127.5 - 1` → `[-1, 1]` (mean = std = 0.5, **not** ImageNet); bilinear stretch-resize to 320×320.

**GPU compatibility**: BANNED NONE, Flex/Custom NONE, max tensor ndim 4, 0 dynamic dims (ops include `SUM×8` = SqueezeExcitation global pools, `TRANSPOSE×11`). **On-device verified (Pixel 8a, Tensor G3)**: CompiledModel GPU delegates all 286 graph nodes to OpenCL (`LITERT_CL`, 1 partition, no CPU fallback) and runs the live camera at **~30 FPS** with correct detections.

**Conversion**: `ssdlite/scripts/convert_ssdlite.py` (litert-torch, 4D-head-tap, FP16 `float_casting`) + `ssdlite/scripts/validate_decode.py` (decode parity vs torchvision).

# Multi-Object Tracking

### YOLO + DeepSORT (OSNet)

| | |
|---|---|
| **Module** | [`yolo-tracking/`](yolo-tracking/) |
| **Detection** | YOLO11n — 384×384, 10 MB |
| **Re-ID** | OSNet x0.25 — 256×128 → 512-dim embedding, ~1.4 MB |
| **Tracker** | DeepSORT (Kalman + Hungarian + cascade matching) |
| **Pipeline** | YOLO detect → OSNet Re-ID per crop → DeepSORT track |

Real-time multi-object tracking with appearance-based re-identification. YOLO11n detects objects, OSNet x0.25 extracts 512-dim appearance embeddings from each detection crop, and DeepSORT maintains track identities using cosine similarity on embeddings gated by Mahalanobis distance from Kalman-predicted positions.

Both ML models run on **CompiledModel GPU**. The tracker logic (Kalman filter, Hungarian algorithm, cascade matching) runs in Kotlin on CPU.

| Model | Download Link | Size | Input | Output | Original Project | License |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- |
| YOLO11n | [yolo11n.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/yolo11n.tflite) | 10 MB | Float32 [1, 384, 384, 3] NHWC | Float32 [1, 84, 3024] | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 |
| OSNet x0.25 | [osnet_x0_25.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v3/osnet_x0_25.tflite) | 867 KB | Float32 [1, 3, 256, 128] NCHW | Float32 [1, 512] | [KaiyangZhou/deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) | [MIT](https://github.com/KaiyangZhou/deep-person-reid/blob/master/LICENSE) |

**Preprocessing**: YOLO — RGB 0-1. OSNet — RGB with ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), NCHW layout.

**Conversion**: `yolo-tracking/scripts/convert_osnet.py` — uses `litert_gpu_toolkit.convert_for_gpu()`. OSNet is a pure CNN, no special GPU patches needed.

# Video Action Recognition

### MoViNet-A0 (streaming, Kinetics-600)

The first **video-input** model in this zoo: it recognises *actions* across a stream of camera frames (not a single image), one frame at a time, with constant memory. [MoViNet-A0](https://arxiv.org/abs/2103.11511) streaming variant (Google Research), trained on **Kinetics-600** (600 action classes), running **fully on CompiledModel GPU**.

MoViNet is a causal 3D CNN whose temporal convolutions and global-average-pools each keep a small buffer of the recent past, so it can be fed one frame at a time and sharpens its prediction as more frames of the same action arrive. The stock streaming graph carries that history in **5D** state tensors `[1, T, H, W, C]`, which the GPU delegate cannot compile (all tensors must be ≤4D). So the model is re-authored as a **single-frame, 4D-only functional forward** with every recurrent buffer threaded explicitly through the graph I/O.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| MoViNet-A0 stream | [movinet_a0_stream.tflite](https://huggingface.co/litert-community/MoViNet-A0-Stream-LiteRT) | 15 MB | frame [1, 3, 172, 172] NCHW + 46 state tensors | logits [1, 600] + 27 state tensors | [Atze00/MoViNet-pytorch](https://github.com/Atze00/MoViNet-pytorch) ([google-research/movinet](https://github.com/tensorflow/models/tree/master/official/projects/movinet)) | [Apache-2.0](https://github.com/Atze00/MoViNet-pytorch/blob/main/LICENSE) | [movinet/](movinet/) |

**I/O** (47 inputs / 28 outputs) — `input[0]` = current RGB frame (NCHW, 0..1); `input[1..28]` = 28 temporal-conv stream buffers `[1,C,H,W]`; `input[29..44]` = 16 streaming avg-pool running sums `[1,C,1,1]`; `input[45]` = `inv_count` (1/frame-number); `input[46]` = constant `1.0`. `output[0]` = Kinetics-600 logits; `output[1..11]` = current per-conv frames; `output[12..27]` = fresh per-frame means. The **stream-buffer shift register and pool running-sum accumulation are done host-side** — the graph consumes recurrent state but only emits fresh tensors.

**Conversion** (`movinet/scripts/build_movinet.py`, litert-torch): temporal depthwise convs (kernel 3/5 over the stream buffer) become a per-channel weighted sum of the buffered frames; streaming pools become `avg = (running_sum + mean) * inv_count`; the tf-`same` residual average pool is reformulated as `count_include_pad=True` + a constant boundary-correction mask so it lowers to `AVERAGE_POOL_2D + MUL`. Result: **all float32, 0 tensors of rank > 4, 0 banned ops, 0 composites** — matches the original PyTorch model bit-for-bit (corr 0.99999999999). Keeping the recurrent state in-graph tripped three silent Mali `CompiledModel` bugs (input-passed-through-to-output loses its compute use; a `state + tensor` output reads zero; a conv output that is both consumed and emitted has its emitted copy corrupted ~2.5× → fp16 blow-up over frames), so all state plumbing is host-side and each emitted stream frame is decoupled from its compute use by a multiply against the runtime `1.0` input. Device GPU (Pixel 8a) locks onto "jumping jacks" within a few frames.

**Sample app**: [movinet/](movinet/) — live camera → per-frame inference → top-5 Kinetics-600 action bars. Tap to restart the classification window.

# Semantic Segmentation

### PIDNet-S (real-time, Cityscapes)

Real-time **semantic segmentation** running fully on the LiteRT `CompiledModel` GPU. [PIDNet-S](https://arxiv.org/abs/2206.02066) (CVPR 2023) segments a road scene into the **19 Cityscapes classes** (road, sidewalk, building, car, person, sky, …) at ~17 FPS on a Pixel 8a. PIDNet is a three-branch CNN (P: detail, I: context, D: boundary) — a **pure CNN that converts to a fully GPU-compatible graph with zero patches**.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| PIDNet-S | [pidnet_s.tflite](https://huggingface.co/litert-community/PIDNet-S-Cityscapes-LiteRT) | 30 MB | Float32 [1, 3, 1024, 1024] NCHW (ImageNet-norm) | Float32 [1, 19, 128, 128] logits | [XuJiacong/PIDNet](https://github.com/XuJiacong/PIDNet) | [MIT](https://github.com/XuJiacong/PIDNet/blob/main/LICENSE) | [pidnet/](pidnet/) |

**Preprocessing**: RGB, resize to 1024×1024, ImageNet normalization (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]), NCHW. **Postprocessing**: argmax over the 19 channels per pixel → Cityscapes-colored label map (1/8 res) → upscale.

**Conversion** (`pidnet/scripts/build_pidnet.py`, litert-torch): PIDNet has no attention, no dynamic shapes at a fixed input, and `align_corners=False` on every bilinear resize, so it converts with **zero GPU patches** — `CONV_2D` ×75, `RESIZE_BILINEAR` ×11, `AVERAGE_POOL_2D`, `ADD`/`MUL`/`SUB`/`SUM`, `LOGISTIC`; **0 tensors of rank > 4, 0 banned ops**. CPU-exact vs PyTorch (corr 0.99999999999, 100% argmax); device Mali GPU (fp16) agrees at 97% of pixels with correct classes (~59 ms/frame at 1024²). The trained weights are loaded from an ONNX mirror whose initializer names match the original repo's PyTorch keys.

**Sample app**: [pidnet/](pidnet/) — live camera → PIDNet-S GPU → Cityscapes-colored segmentation overlay.

# Pose Estimation

### YOLO26n-pose

Real-time human pose estimation with Ultralytics YOLO26n-pose. 17 COCO keypoints + skeleton overlay, runs on CompiledModel GPU. Three input modes in the sample app: live camera, picked image, picked video — all share the same pose decoder.

Converted via **litert-torch** by wrapping the head with `end2end=False, export=True, format='tflite'`. This bypasses the default end-to-end NMS-free path (which compiles to GPU-incompatible `TOPK_V2`/`GATHER`) and exposes the legacy one-to-many head output. Ultralytics' default ONNX → onnx2tf path breaks on the YOLO26 backbone (`model.2/m.0/Add` channel mismatch), so the conversion goes PyTorch → litert-torch directly, the same path used for MobileSAM, RMBG, and DSINE in this repo.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [yolo26n_pose.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/yolo26n_pose.tflite) | 12 MB | Float32 [1, 3, 384, 384] NCHW | Float32 [1, 56, 3024] | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) | [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) | [yolo-pose/](yolo-pose/) |

**Output format**: `[1, 56, N]` — `4 bbox (cx, cy, w, h) + 1 person conf + 17 keypoints * 3 (x, y, vis)`. Bbox is YOLO **xywh center format** (the legacy one-to-many head emits xywh, not xyxy). Bbox and keypoint xy values are in input image pixel space (0..384); person confidence and per-keypoint visibility are sigmoid-activated (0..1). Requires NMS post-processing.

**Preprocessing**: RGB normalized to 0-1 (divide by 255), planar NCHW layout. No ImageNet mean/std.

**Sample app**: [yolo-pose/](yolo-pose/) — Camera / Image / Video mode toggle, skeleton overlay matching either FILL_CENTER (camera) or FIT_CENTER (image/video).

### RTMPose-s

RTMPose-s (mmpose, CSPNeXt + RTMCC/SimCC head): the SOTA real-time **top-down** 2D human pose model — 17 COCO keypoints for a centered person — running **fully on the GPU** (`256/256` LITERT_CL on a Pixel 8a, **~4 ms**, fp16 **11.1 MB**). Apache-2.0 (vs the YOLO pose model's AGPL), device-vs-PyTorch SimCC corr **0.999**, keypoints within **0.3 px**.

Converted via **litert-torch** with two numerically-exact, on-device-only re-authorings (both pass the desktop op-check yet were needed for a correct Mali result — *residency ≠ correctness*): (1) the RTMCC **`ScaleNorm` (RMS)** input reaches ≈|274| so its `Σx²`≈3.6M **overflows fp16** on Mali → `norm=∞` → all-zero head; fixed by scaling `x` down before squaring (same class as the NAFNet SafeLayerNorm). (2) The GAU attention **`act@act` BMM** → broadcast-multiply + reduce-sum (K=17 tokens).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [rtmpose_s_fp16.tflite](https://huggingface.co/litert-community/RTMPose-s-LiteRT) | 11.1 MB | Float32 [1, 3, 256, 192] NCHW | simcc_x [1,17,384], simcc_y [1,17,512] | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | [Apache-2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) | [rtmpose/](rtmpose/) |

**Output format**: two 1D SimCC distributions per keypoint; argmax over the bins (÷ split=2) → pixel x/y. **Preprocessing**: center-crop to 3:4, resize 192×256, ImageNet 0-255 normalize, NCHW. Top-down (one centered person).

**Sample app**: [rtmpose/](rtmpose/) — image picker + COCO skeleton overlay.


### RTMW-m (whole-body, 133 keypoints)

RTMW-m (mmpose, CSPNeXt + CSPNeXtPAFPN neck + RTMW/SimCC head): **whole-body** 2D pose — **133 COCO-WholeBody keypoints** (17 body + 6 feet + 68 face + 42 hands) for a centered person. The model ControlNet/animation pipelines use. Runs **fully on the GPU** (`531/531` LITERT_CL on a Pixel 8a, **~6 ms**, fp16 **66 MB**), device-vs-PyTorch SimCC corr **0.999**, keypoints within **0.2 px**.

Converted via **litert-torch** with the RTMPose-family re-authorings (SafeRMSNorm for the `ScaleNorm` fp16 overflow + GAU `act@act` BMM → broadcast-reduce) **plus** `nn.PixelShuffle` → depth-to-space `ZeroStuffConvT2d` (the RTMW head's PixelShuffle upsample lowers to a 6D tensor; the fixed depth-to-space `ConvTranspose2d` keeps it 4D — reused from NAFNet/Metric3D).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [rtmw_fp16.tflite](https://huggingface.co/litert-community/RTMW-m-WholeBody-LiteRT) | 66 MB | Float32 [1, 3, 256, 192] NCHW | simcc_x [1,133,384], simcc_y [1,133,512] | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | [Apache-2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) | [rtmw/](rtmw/) |

**Sample app**: [rtmw/](rtmw/) — image picker + whole-body skeleton (body/feet/face/hands color-coded).


### RTMPose-Hand (21 keypoints)

RTMPose-m hand (mmpose, CSPNeXt + RTMCC/SimCC head): **hand** pose — the **21 standard hand keypoints** (wrist + 4 joints × 5 fingers) for a centered hand. Runs **fully on the GPU** (`333/333` LITERT_CL on a Pixel 8a, **~4 ms**, fp16 **28 MB**), device-vs-PyTorch SimCC corr **0.999**. Same RTMPose-family re-authorings as the body model (no PixelShuffle — no neck).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [rtmhand_fp16.tflite](https://huggingface.co/litert-community/RTMPose-Hand-LiteRT) | 28 MB | Float32 [1, 3, 256, 256] NCHW | simcc_x [1,21,512], simcc_y [1,21,512] | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | [Apache-2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) | [rtmhand/](rtmhand/) |

**Sample app**: [rtmhand/](rtmhand/) — image picker + 21-keypoint hand skeleton (per-finger color).


### RTMPose-Animal (AP-10K, 17 keypoints)

[RTMPose](https://github.com/open-mmlab/mmpose) (mmpose, Apache-2.0) **animal pose** trained on **AP-10K**: 17 animal keypoints (eyes, nose, neck, tail root, and the four limbs) for pets / wildlife. The **same model family** as RTMPose-s above — only the config/checkpoint change to AP-10K, and the two on-device Mali fixes (SafeRMSNorm + GAU broadcast-reduce) transfer **unchanged**. Runs **fully on the GPU** (`333/333` LITERT_CL on a Pixel 8a, **~5 ms**, device-vs-PyTorch SimCC corr **0.999**, 17/17 keypoints).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [rtm_animal_fp16.tflite](https://huggingface.co/litert-community/RTMPose-Animal-AP10K-LiteRT) | 27.5 MB | Float32 [1, 3, 256, 256] NCHW | simcc_x [1,17,512], simcc_y [1,17,512] | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | [Apache-2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) | [rtmanimal/](rtmanimal/) |

**Output**: output[0] = simcc_x, output[1] = simcc_y; each keypoint = `argmax` over its 1D SimCC (bins = pixels × 2). **Preprocessing**: center-crop to square, resize 256×256, mmpose mean/std (RGB, 0-255).

**Sample app**: [rtmanimal/](rtmanimal/) — image picker + 17-keypoint AP-10K animal skeleton.

# Document Dewarping

### DewarpNet

Real-time **document dewarping / rectification** running fully on the LiteRT `CompiledModel` GPU. [DewarpNet](https://github.com/cvlab-stonybrook/DewarpNet) (ICCV 2019) flattens a photographed, curved/folded document — the core of a document scanner. Two CNNs (WCNet UNet → BMNet DenseNet) predict a backward-mapping grid on the GPU; the `grid_sample` unwarp is a tiny host-side step. First document-processing model in the zoo.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| DewarpNet | [dewarp.tflite](https://huggingface.co/litert-community/DewarpNet-LiteRT) | 189 MB | Float32 [1, 3, 256, 256] NCHW (BGR, /255) | Float32 [1, 2, 128, 128] backward map | [cvlab-stonybrook/DewarpNet](https://github.com/cvlab-stonybrook/DewarpNet) | [MIT](https://github.com/cvlab-stonybrook/DewarpNet/blob/master/LICENSE) | [dewarp/](dewarp/) |

**Preprocessing**: BGR, resize 256×256, `x/255` (no mean/std), NCHW. **Unwarp (host-side)**: blur the backward map (3×3), resize to the image size, then bilinear `grid_sample(image, map)` → the flattened document.

**Conversion** (`dewarp/scripts/build_dewarp.py`, litert-torch): pure CNN → fully GPU-compatible (**371/371 nodes on the delegate, 1 partition**; device corr 0.999866, ~24 ms) with two exact patches — `ConvTranspose2d` → ZeroStuffConvT2d (Mali rejects `TRANSPOSE_CONV`) and `Hardtanh(0,1)` → `relu(x)-relu(x-1)` (Mali rejects `RELU_0_TO_1`). CPU-exact vs PyTorch (corr 0.9999999999).

**Sample app**: [dewarp/](dewarp/) — live camera → DewarpNet GPU → flattened document.

# Lane Detection

### Ultra-Fast-Lane-Detection

Real-time **lane detection** running fully on the LiteRT `CompiledModel` GPU. [Ultra-Fast-Lane-Detection](https://github.com/cfzd/Ultra-Fast-Lane-Detection) (ECCV 2020) reformulates lane detection as fast **row-wise classification**: the ResNet18 network runs on the GPU, and a tiny host-side arg/expectation decode turns the grid into lane points. First lane-detection model in the zoo; an ADAS building block.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| Ultra-Fast-Lane-Detection (ResNet18, CULane) | [ufld.tflite](https://huggingface.co/litert-community/Ultra-Fast-Lane-Detection-LiteRT) | 178 MB | Float32 [1, 3, 288, 800] NCHW (RGB, ImageNet-norm) | Float32 [1, 201, 18, 4] (griding+1, rows, lanes) | [cfzd/Ultra-Fast-Lane-Detection](https://github.com/cfzd/Ultra-Fast-Lane-Detection) | [MIT](https://github.com/cfzd/Ultra-Fast-Lane-Detection/blob/master/LICENSE) | [ufld/](ufld/) |

**Preprocessing**: RGB, resize 800×288, `x/255` then ImageNet-normalize, NCHW. **Decode (host-side)**: per lane & row anchor, softmax over the 200 grid cells → expectation column (drop if argmax = "no lane" index 200); map column → x via `linspace(0,799,200)`, row anchor → y.

**Conversion** (`ufld/scripts/build_ufld.py`, litert-torch): pure CNN → fully GPU-compatible (**41/41 nodes on the delegate, 1 partition**; device corr 0.999982, ~20 ms) with one patch — the ResNet18 stem `MaxPool2d(padding=1)` `-inf` PADV2 → 0-pad + unpadded maxpool (exact post-ReLU). CPU-exact vs PyTorch (corr 0.9999999999996).

**Sample app**: [ufld/](ufld/) — live camera → UFLD GPU → per-lane points overlaid.

### TwinLiteNet

Real-time **drivable-area + lane-line segmentation** running fully on the LiteRT `CompiledModel` GPU. [TwinLiteNet](https://github.com/chequanghuy/TwinLiteNet) (2023) is an ultra-light ESPNet-based network with two segmentation heads — the ADAS "where can I drive" + "where are the lanes" building block. Only 3.1 MB.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| TwinLiteNet | [twinlite.tflite](https://huggingface.co/litert-community/TwinLiteNet-LiteRT) | 3.1 MB | Float32 [1, 3, 360, 640] NCHW (RGB, /255) | 2× [1, 2, 360, 640] (drivable area + lane line) | [chequanghuy/TwinLiteNet](https://github.com/chequanghuy/TwinLiteNet) | [MIT](https://github.com/chequanghuy/TwinLiteNet/blob/main/LICENSE) | [twinlite/](twinlite/) |

**Preprocessing**: RGB, resize 640×360, `x/255`, NCHW. **Decode**: `argmax` over the 2 classes of each head → drivable-area mask + lane mask.

**Conversion** (`twinlite/scripts/build_twinlite.py`, litert-torch): pure CNN → fully GPU-compatible (**270/270 nodes on the delegate, 1 partition**; device corr 0.99997/0.99998, ~44 ms) with one patch — `ConvTranspose2d` → ZeroStuffConvT2d (Mali rejects `TRANSPOSE_CONV`). CPU-exact vs PyTorch (corr 1.0).

**Sample app**: [twinlite/](twinlite/) — live camera → TwinLiteNet GPU → drivable area (green) + lanes (red).

# Super-Resolution

### EDSR (×4)

Real-time **×4 single-image super-resolution** running fully on the LiteRT `CompiledModel` GPU. [EDSR](https://arxiv.org/abs/1707.02921) (CVPR 2017 winner) upscales a low-res image 4× with sharp detail. First super-resolution model in the zoo.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| EDSR-base (×4) | [edsr.tflite](https://huggingface.co/litert-community/EDSR-x4-LiteRT) | 7.7 MB | Float32 [1, 3, 128, 128] NCHW (RGB, /255) | Float32 [1, 3, 512, 512] (RGB 0–1) | [eugenesiow/edsr-base](https://huggingface.co/eugenesiow/edsr-base) | [Apache-2.0](https://github.com/eugenesiow/super-image/blob/main/LICENSE) | [edsr/](edsr/) |

**Preprocessing**: RGB, `x/255`, NCHW. **Output**: clamp 0–1, ×255.

**Conversion** (`edsr/scripts/build_edsr.py`, litert-torch): pure CNN, but the **PixelShuffle** upsampler lowers to rank-5/6 reshapes the Mali delegate rejects (the classic super-resolution wall). Exact fix — **PixelShuffle(r) ≡ a fixed-weight `ConvTranspose2d(stride=r)`** → ZeroStuffConvT2d. Result: **68/68 nodes on the delegate, 1 partition**; device corr 0.999946, ~23 ms. CPU-exact vs PyTorch (corr 1.0). This patch also unblocks other PixelShuffle SR models.

# Image Dehazing

### DehazeFormer-MCT

Real-time **image dehazing** with the network fully on the LiteRT `CompiledModel` GPU. [DehazeFormer](https://github.com/IDKiro/DehazeFormer) (TIP 2023, MCT curve-mapping variant trained on a mixed dataset for real-world haze) removes fog / haze / smoke and restores contrast. The 256×256 network predicts 72 per-pixel curve parameters; the curves are applied to the **full-resolution** frame host-side, so output resolution is independent of network resolution.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| DehazeFormer-MCT (mixed) | [dehazeformer_base.tflite](https://huggingface.co/litert-community/DehazeFormer-MCT-LiteRT) | 17 MB | Float32 [1, 3, 256, 256] NCHW (RGB, [-1,1]) | Float32 [1, 72, 256, 256] curve params | [IDKiro/DehazeFormer](https://github.com/IDKiro/DehazeFormer) | [MIT](https://github.com/IDKiro/DehazeFormer/blob/main/LICENSE) | [dehaze/](dehaze/) |

**Preprocessing**: RGB, `x/255*2-1`, NCHW at 256×256. **Decode (host-side)**: trilinear curve lookup per full-res pixel — `out[c] = Σᵢ trilinear(curve[c][i], depth=xᵢ, y, x)`, then `clamp(-1,1)*0.5+0.5` (exact official grid_sample mapping, replica corr 1.0).

**Conversion** (`dehaze/scripts/build_dehaze.py`, litert-torch): Swin-style windowed attention re-authored with the established recipes — window partition/reverse ≤4D, qkv channel slices, baked relative-position bias, reflect pads → slice+concat (litert-torch lowers `reflection_pad2d` to banned `GATHER_ND`, **including padding=0 reflect convs**), SKFusion 5D→4D pairwise softmax, Conv+PixelShuffle → ZeroStuffConvT2d. ⭐New Mali finding: a single `MEAN` over C·H·W (1.5M elements) **overflows the fp16 accumulator** → NaN; RLN global norm + SKFusion global pool re-authored as **hierarchical means** (equal-window `avg_pool` stages, mathematically identical). Result: **2042/2042 nodes on the delegate, 1 partition**; device corr 0.999998, E2E vs the official pipeline corr 0.999997, ~255 ms/frame. Desktop corr vs PyTorch 1.0000000.

**Sample app**: [dehaze/](dehaze/) — live camera → DehazeFormer GPU + host curve mapping → dehazed frame full-screen, tap to compare.

**Sample app**: [edsr/](edsr/) — live camera → EDSR GPU → ×4 super-resolved center region.

# Clothing Segmentation

### Cloth Segmentation (U²-Net)

Real-time **clothing segmentation** running fully on the LiteRT `CompiledModel` GPU. [cloth-segmentation](https://github.com/levindabhi/cloth-segmentation) is a U²-Net trained on iMaterialist-Fashion to segment **upper-body / lower-body / full-body clothing** — the building block for virtual try-on and fashion apps.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| Cloth Segmentation (U²-Net) | [clothseg.tflite](https://huggingface.co/litert-community/Cloth-Segmentation-U2Net-LiteRT) | 176 MB | Float32 [1, 3, 768, 768] NCHW (RGB, [-1,1]) | Float32 [1, 4, 768, 768] (argmax → clothing class) | [levindabhi/cloth-segmentation](https://github.com/levindabhi/cloth-segmentation) | [MIT](https://github.com/levindabhi/cloth-segmentation/blob/main/LICENSE) | [clothseg/](clothseg/) |

**Preprocessing**: RGB, resize 768×768, `(x/255 - 0.5)/0.5`, NCHW. **Decode**: `argmax` over the 4 classes → 0 background, 1 upper body, 2 lower body, 3 full body.

**Conversion** (`clothseg/scripts/build_clothseg.py`, litert-torch): pure CNN → fully GPU-compatible (**254/254 nodes on the delegate, 1 partition**; device corr 0.999798, ~88 ms) with one defensive patch — `align_corners=True` → `False`. CPU-exact vs PyTorch (corr 1.0). ⚠ Strip the `module.` prefix when loading the checkpoint.

**Sample app**: [clothseg/](clothseg/) — live camera → U²-Net GPU → clothing segments (upper/lower/full).

# Portrait Sketch

### U²-Net Portrait

Real-time **portrait sketch generation** running fully on the LiteRT `CompiledModel` GPU. The [U²-Net](https://github.com/xuebinqin/U-2-Net) portrait model turns a face photo into a **hand-drawn pencil line portrait** — a fun creative / AR filter.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| U²-Net Portrait | [portrait.tflite](https://huggingface.co/litert-community/U2Net-Portrait-Sketch-LiteRT) | 176 MB | Float32 [1, 3, 512, 512] NCHW (RGB, ImageNet-norm) | Float32 [1, 1, 512, 512] (0–1) | [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net) | [Apache-2.0](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE) | [portrait/](portrait/) |

**Preprocessing**: RGB, resize 512×512, `x/255` then ImageNet-normalize, NCHW. **Decode**: min-max normalize the output, then invert (`1−x`) for dark strokes on white paper.

**Conversion** (`portrait/scripts/build_portrait.py`, litert-torch): pure CNN → fully GPU-compatible (**893/893 nodes on the delegate, 1 partition**; device corr 0.998683, ~12 ms) with one defensive patch — `align_corners=False`. CPU-exact vs PyTorch (corr 1.0).

**Sample app**: [portrait/](portrait/) — live camera → U²-Net GPU → live pencil portrait.

# Face Liveness / Anti-Spoofing

### Silent-Face (MiniFASNetV2)

Real-time **face liveness / anti-spoofing** running fully on the LiteRT `CompiledModel` GPU. [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) detects **presentation attacks** — a printed photo or a replayed screen shown to the camera — so a live face passes and a fake is rejected. The anti-fraud building block for face login / e-KYC. Tiny (1.85 MB).

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| Silent-Face (MiniFASNetV2) | [silentface.tflite](https://huggingface.co/litert-community/Silent-Face-Anti-Spoofing-LiteRT) | 1.85 MB | Float32 [1, 3, 80, 80] NCHW (BGR, 0-255, face crop) | Float32 [1, 3] softmax (class 1 = live) | [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) | [Apache-2.0](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/LICENSE) | [liveness/](liveness/) |

**Preprocessing**: face crop made like Minivision's `CropImage` (2.7× the face box around its center, reduced to fit the image, shifted inward at an image edge), BGR, resize 80×80, raw 0-255 (not divided by 255), NCHW. **Decode**: softmax; class 1 = live, 0 & 2 = spoof (print / replay); live score = `output[1]`.

**Conversion** (`liveness/scripts/build_silentface.py`, litert-torch): pure CNN → fully GPU-compatible (**168/168 nodes on the delegate, 1 partition**; device corr 1.0, ~5 ms) with zero patches — PReLU lowers to GPU-clean relu ops. CPU-exact vs PyTorch (corr 1.0).

**Sample app**: [liveness/](liveness/) — live camera → MiniFASNetV2 GPU → LIVE / SPOOF verdict.

# Head Pose Estimation

### 6DRepNet

Real-time **6-DoF head pose estimation** running fully on the LiteRT `CompiledModel` GPU. [6DRepNet](https://github.com/thohemp/6DRepNet) (ICIP 2022) regresses a continuous 6D rotation from a face crop — yaw / pitch / roll for driver-monitoring, AR, and attention. RepVGG (deploy) backbone.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| 6DRepNet | [6drepnet.tflite](https://huggingface.co/litert-community/6DRepNet-HeadPose-LiteRT) | 157 MB | Float32 [1, 3, 224, 224] NCHW (RGB, ImageNet-norm, face crop) | Float32 [1, 6] (6D rotation) | [thohemp/6DRepNet](https://github.com/thohemp/6DRepNet) | [MIT](https://github.com/thohemp/6DRepNet/blob/master/LICENSE) | [sixdrepnet/](sixdrepnet/) |

**Preprocessing**: face crop, resize 224×224, RGB, ImageNet-normalize, NCHW. **Decode (host-side)**: Gram-Schmidt the 6D → 3×3 rotation matrix → Euler `pitch=atan2(R21,R22)`, `yaw=atan2(-R20,√(R00²+R10²))`, `roll=atan2(R10,R00)`.

**Conversion** (`sixdrepnet/scripts/build_6drepnet.py`, litert-torch): deploy-mode RepVGG (plain convs) → fully GPU-compatible (**36/36 nodes on the delegate, 1 partition**; device corr 0.9993, ~21 ms) with zero patches. Use the deploy weights (fused `rbr_reparam`). CPU-exact vs PyTorch (corr 1.0).

**Sample app**: [sixdrepnet/](sixdrepnet/) — live camera → 6DRepNet GPU → 3D head-pose axes.

# Camouflaged Object Detection

### SINet-V2

Real-time **camouflaged object detection** running fully on the LiteRT `CompiledModel` GPU. [SINet-V2](https://github.com/GewelsJI/SINet-V2) (TPAMI 2022) finds objects that **blend into their background** — hidden animals, concealed items, defect/polyp-style targets — where ordinary segmentation fails.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| SINet-V2 (Res2Net-50) | [sinet.tflite](https://huggingface.co/litert-community/SINet-V2-Camouflage-LiteRT) | 100 MB | Float32 [1, 3, 352, 352] NCHW (RGB, ImageNet-norm) | Float32 [1, 1, 352, 352] sigmoid | [GewelsJI/SINet-V2](https://github.com/GewelsJI/SINet-V2) | [Apache-2.0](https://github.com/GewelsJI/SINet-V2) | [sinet/](sinet/) |

**Preprocessing**: RGB, resize 352×352, ImageNet-normalize, NCHW. **Output**: sigmoid map, high = concealed object; resize + threshold/overlay.

**Conversion** (`sinet/scripts/build_sinet.py`, litert-torch): pure CNN → fully GPU-compatible (**2447/2447 nodes on the delegate, 1 partition**; device corr 0.994) with two patches — ZeroPadMaxPool for the Res2Net stem + `align_corners=False`. CPU-exact vs PyTorch (corr 0.997).

**Sample app**: [sinet/](sinet/) — live camera → SINet-V2 GPU → concealed objects highlighted.

# Crowd Counting

### DM-Count

Real-time **crowd counting** running fully on the LiteRT `CompiledModel` GPU. [DM-Count](https://github.com/cvlab-stonybrook/DM-Count) (NeurIPS 2020) regresses a person **density map** whose sum is the crowd size — it counts hundreds of people where detector-based counting saturates.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| DM-Count (VGG19, UCF-QNRF) | [dmcount.tflite](https://huggingface.co/litert-community/DM-Count-Crowd-LiteRT) | 86 MB | Float32 [1, 3, 512, 512] NCHW (RGB, ImageNet-norm) | Float32 [1, 1, 64, 64] density map | [cvlab-stonybrook/DM-Count](https://github.com/cvlab-stonybrook/DM-Count) | [MIT](https://github.com/cvlab-stonybrook/DM-Count/blob/master/LICENSE) | [crowdcount/](crowdcount/) |

**Preprocessing**: RGB, resize 512×512, ImageNet-normalize, NCHW. **Output**: non-negative density map at 1/8 resolution; `sum(map)` = estimated person count, normalize per-frame for the heatmap overlay.

**Conversion** (`crowdcount/scripts/build_dmcount.py`, litert-torch): pure CNN (VGG19 + conv regression head) → fully GPU-compatible (**30/30 nodes on the delegate, 1 partition**; device corr 0.99998, count within 0.4%) with **one exact rewrite** — the mid-graph `F.upsample_bilinear` (align_corners=True `RESIZE_BILINEAR`, banned on the delegate) is a linear operator, re-authored as two constant-matrix multiplies (→ `FULLY_CONNECTED`; the constant must be on the RHS — the delegate rejects `BATCH_MATMUL` with a constant LHS). Desktop corr vs PyTorch 1.000000.

**Sample app**: [crowdcount/](crowdcount/) — live camera → DM-Count GPU → density heatmap + live person count.

# Instance Segmentation

### YOLACT-ResNet50

Real-time **instance segmentation** (per-object COCO masks) running fully on the LiteRT `CompiledModel` GPU. [YOLACT](https://arxiv.org/abs/1904.02689) (ICCV 2019): the network (ResNet50 + FPN + protonet + heads) runs on the GPU; the lightweight decode (NMS + linear-combination masks) runs host-side — the RF-DETR raw-head pattern. First instance-segmentation model in the zoo.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| YOLACT-ResNet50 | [yolact.tflite + priors.bin](https://huggingface.co/litert-community/YOLACT-ResNet50-LiteRT) | 125 MB | Float32 [1, 3, 550, 550] NCHW (BGR) | loc [1,19248,4] + conf [1,19248,81] + mask [1,19248,32] + proto [1,138,138,32] | [dbolya/yolact](https://github.com/dbolya/yolact) | [MIT](https://github.com/dbolya/yolact/blob/master/LICENSE) | [yolact/](yolact/) |

**Preprocessing**: BGR, resize 550×550, `(x - [103.94,116.78,123.68]) / [57.38,57.12,58.40]` (no /255), NCHW. **Decode (host-side)**: SSD box decode vs the baked 19248 priors (variances [0.1,0.2]) → per-class NMS (IoU 0.5) → lincomb masks `sigmoid(proto @ coeff)` cropped to each box.

**Conversion** (`yolact/scripts/build_yolact.py`, litert-torch): base YOLACT (no deformable conv) is a pure CNN → fully GPU-compatible (**138/138 nodes on the delegate, 1 partition**; device corr 0.99999–1.0 on all 4 outputs, ~41 ms) with **one patch** — the ResNet50 stem `MaxPool2d(padding=1)` lowers to a `-inf` PADV2 (rejected by Mali), replaced by a 0-pad + unpadded maxpool (exact post-ReLU); the scripted FPN is made traceable by disabling YOLACT's JIT. The 3D `[1,19248,C]` head outputs survive the Mali delegate. CPU-exact vs PyTorch (corr 1.0).

**Sample app**: [yolact/](yolact/) — live camera → YOLACT GPU → colored instance masks + boxes + COCO labels.

# Segmentation

### MobileSAM

MobileSAM: Fast Segment Anything on mobile. Tap anywhere to segment — encoder runs once per image (GPU), decoder runs per tap (CPU). Based on TinyViT encoder (6.1M params) + SAM mask decoder (4.1M params).

Encoder converted via **litert-torch** (the only converter that preserves Vision Transformer attention accuracy). Decoder runs on ONNX Runtime due to TFLite conversion limitations with cross-attention.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Encoder | [mobilesam_encoder.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/mobilesam_encoder.tflite) | 28 MB | Float32 [1, 3, 1024, 1024] NCHW | Float32 [1, 256, 64, 64] NCHW | CompiledModel GPU |
| Decoder | [mobilesam_decoder.onnx](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/mobilesam_decoder.onnx) | 16 MB | Embeddings + point coords | Mask [1, 1, 1024, 1024] + IoU | ONNX Runtime CPU |

**Preprocessing**: RGB with `mean=[123.675, 116.28, 103.53]`, `std=[58.395, 57.12, 57.375]`. NCHW planar layout.

**Decoder inputs**: `image_embeddings` [1,256,64,64] + `point_coords` [1,2,2] + `point_labels` [1,2] + `mask_input` [1,1,256,256] + `has_mask_input` [1] + `orig_im_size` [2]

**Sample app**: [mobilesam/](mobilesam/) — Image picker + tap-to-segment with mask overlay.

**Original project**: [ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM) | [Apache-2.0](https://github.com/ChaoningZhang/MobileSAM/blob/master/LICENSE)

### SAM 2.1 (Hiera-Tiny)

The **full** SAM 2.1 (Meta) — the Hiera hierarchical ViT, not the distilled EdgeTAM — running entirely on **CompiledModel GPU**. Tap a point, get a mask. The heavy Hiera image encoder runs once per image; the tiny mask decoder runs per tap. Also the subject of a cross-framework benchmark: **[LiteRT vs MLX on the same Apple GPU](sam2/BENCHMARK.md)**.

Converted with **litert-torch** from the `transformers` `Sam2Model`. The SAM 2 mask decoder converts unchanged; the Hiera encoder needs three numerically-exact rewrites (parity held at corr 1.0 after each): **bake the windowed positional embedding** (constant for a fixed 1024² input — removes the bicubic `GATHER_ND` and the tiled `BROADCAST_TO`), **4-D window partition/unpartition** (the upstream 6-D `view`+`permute` becomes split-H→transpose→split-W; ML Drift rejects >4-D tensors), and **4-D multi-scale attention** (the fused 5-D `qkv` reshape becomes a channel-wise q/k/v slice). Result: `banned ops = NONE`, `>4-D tensors = 0` for both graphs.

> ⚠ **Keep the batch dim in attention.** A rank-3 attention (`q/k/v` shaped `[heads, N, d]`) compiles, delegates every node, passes the op gate and matches PyTorch on the host — yet ML Drift **silently mis-computes it** (corr 0.265 vs CPU on a Pixel 8a; still 0.473 with fp32 GPU compute forced, so it is a correctness bug, not an fp16 wall). See [GPU Compatibility Notes](#gpu-compatibility-notes).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Encoder | [sam2_encoder.tflite](https://huggingface.co/mlboydaisuke/SAM2-hiera-tiny-LiteRT) | 80 MB | Float32 [1, 3, 1024, 1024] NCHW | Float32 [1, 4194304] (ie \| fpn0 \| fpn1) | CompiledModel GPU |
| Decoder | [sam2_decoder.tflite](https://huggingface.co/mlboydaisuke/SAM2-hiera-tiny-LiteRT) | 17 MB | Float32 [1, 4194816] (ie \| sparse \| fpn0 \| fpn1) | Masks [1, 3, 256, 256] | CompiledModel GPU |

**Preprocessing**: resize to 1024×1024, divide by 255, ImageNet mean/std `[0.485,0.456,0.406]`/`[0.229,0.224,0.225]`, NCHW planar. The point→token prompt encoder runs in Kotlin/Swift from `sam2_prompt.bin`.

**Fidelity**: converted graphs match the PyTorch model at corr **1.0** (mask IoU 1.0/0.997/1.0). Device (all `fullyGPU`, mask foreground ≈ the 64.9k-px reference): Pixel 8a GPU enc **610 ms** / dec **76 ms**; iPhone 17 Pro (Metal) enc **248 ms** / dec **16 ms**.

**Sample apps**: [sam2/](sam2/) (Android, tap-to-segment + headless benchmark), [sam2-ios/](sam2-ios/) (iOS, LiteRT `CompiledModel` C API on Metal), [sam2-mlx-ios/](sam2-mlx-ios/) (iOS, a full **mlx-swift** port of the MLX SAM 2 image path, corr 1.0 vs the Python reference — used as the MLX side of the benchmark). Conversion: [sam2/scripts/convert_sam2.py](sam2/scripts/convert_sam2.py).

**Original project**: [facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) ([facebookresearch/sam2](https://github.com/facebookresearch/sam2)) | [Apache-2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE)

### EdgeTAM (SAM2)

EdgeTAM (Meta, CVPR 2025): on-device Segment Anything 2. Tap an object to segment it. RepViT backbone + FPN neck encoder (runs once per image) and a SAM2 mask decoder (runs per tap) — **both on CompiledModel GPU**. Image-segment mode only (the novel 2D Spatial Perceiver lives in the video-memory path, skipped). 9.1M params.

Converted via **litert-torch** (MobileSAM-style split): image **encoder** (image → embeddings + FPN), a tiny **prompt encoder in Kotlin** (point → sparse embedding, bit-exact vs the model — the positional `coords @ Gaussian` trips a `batch_matmul` converter pass, so it stays off-graph), and the mask **decoder** (embeddings + FPN + sparse → masks). Both graphs use a single concatenated input/output so CompiledModel never maps same-sized tensors by order. GPU-compat patches: **SqueezeExcite global avg-pool `mean((2,3))` → two single-axis means** (a single multi-axis `SUM` over ~65k elements silently returns NaN on the Pixel 8a ML Drift delegate — see [GPU Compatibility Notes](#gpu-compatibility-notes)), **ConvTranspose2d → zero-stuff + Conv2d** (`TRANSPOSE_CONV` rejected on-device), and a 4D mask decoder. Exact erf-GELU is kept (it is GPU-correct; the sigmoid approximation hurt mask quality).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Encoder | [edgetam_encoder.tflite](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT) | 10 MB | Float32 [1, 3, 1024, 1024] NCHW | Float32 [1, 4194304] (ie \| fpn0 \| fpn1) | CompiledModel GPU |
| Decoder | [edgetam_decoder.tflite](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT) | 17 MB | Float32 [1, 4194816] (ie \| sparse \| fpn0 \| fpn1) | Masks [1, 3, 256, 256] | CompiledModel GPU |

**Preprocessing**: resize to 1024×1024, divide by 255, ImageNet mean/std `[0.485,0.456,0.406]`/`[0.229,0.224,0.225]`, NCHW planar.

**Fidelity**: split pipeline corr **1.0** vs the full PyTorch model; on-device circle self-test `mask_fg=11376` (PyTorch ≈ 11816). Pixel 8a GPU: encoder ~110–220 ms (first run includes shader compile), decoder ~60 ms/tap → interactive tap-to-segment.

**Sample app**: [edgetam/](edgetam/) — image picker + tap-to-segment with mask overlay. Conversion: [edgetam/scripts/convert_edgetam.py](edgetam/scripts/convert_edgetam.py).

**Original project**: [facebook/EdgeTAM](https://github.com/facebookresearch/EdgeTAM) ([yonigozlan/EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf)) | [Apache-2.0](https://github.com/facebookresearch/EdgeTAM/blob/main/LICENSE)

### EdgeTAM Video (SAM2 tracking)

EdgeTAM's full **video object tracking** (Segment Anything 2 memory mechanism) running on-device on CompiledModel GPU — tap an object on the first frame and it is segmented and **tracked across the following frames**, on the GPU. This is the SAM2 memory pipeline (not per-frame re-segmentation): each frame's mask conditions the next via a rolling memory bank.

Four stateless per-frame graphs run on the GPU; the rolling memory bank (7 spatial-memory frames + up to 16 object-pointer frames) is managed in Kotlin — the standard on-device SAM2 split. Verified frame-by-frame **IoU ~1.0** vs the HF PyTorch model, and **on-device GPU tracking verified** on a Pixel 8a (the mask follows a moving target within ~1 px/frame).

| Graph | Role | Size (FP16) |
| ----- | ---- | ----------- |
| [encode.tflite](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT)   | frame → image features + FPN                          | 10 MB |
| [memcond.tflite](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT) | memory attention over the fixed-7 bank (masked) → conditioned features | 26 MB |
| [decode.tflite](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT)   | mask decoder → 3 masks + IoU + object pointers + score | 18 MB |
| [memorize.tflite](https://huggingface.co/mlboydaisuke/EdgeTAM-LiteRT) | memory encoder + 2D Spatial Perceiver → new memory | 5 MB |

**Conversion** (litert-torch): the memory attention's **RoPE** (5D `rotate_pairwise`) is rewritten as a baked even/odd projection permutation + `rotate_half` with constant cos/sin; the cross-attention temporal/spatial 5D regroup is replaced by a constant masked `cos_k`; the 2D Spatial Perceiver's **Swin-style window partition (6D)** is replaced by a **grouped one-hot `Conv2d` space-to-depth** (stays 4D — the trick that lets window attention run on CompiledModel GPU at all); and several on-device-only fixes (constant-input `MEAN`/`DIV`/`SELECT` are rejected by ML Drift: latents tainted to runtime, single-key softmax skipped, sine position-encodings baked). See [GPU Compatibility Notes](#gpu-compatibility-notes) and [edgetam-video/scripts/convert_edgetam_video.py](edgetam-video/scripts/convert_edgetam_video.py).

**Preprocessing**: per-frame resize to 1024×1024, divide by 255, ImageNet mean/std, NCHW planar.

**Sample app**: [edgetam-video/](edgetam-video/) — pick a video, tap an object on the first frame, watch the tracked mask overlay play back. Pixel 8a GPU ~0.45 s/frame (offline). Reference pipeline: [edgetam-video/scripts/deploy_ref_flat.py](edgetam-video/scripts/deploy_ref_flat.py).

**Original project**: [facebook/EdgeTAM](https://github.com/facebookresearch/EdgeTAM) ([yonigozlan/EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf)) | [Apache-2.0](https://github.com/facebookresearch/EdgeTAM/blob/main/LICENSE)

# Background Removal

### RMBG-1.4 (ISNet)

RMBG-1.4: High-quality background removal based on ISNet (U2-Net variant). Pure CNN architecture — 44M params, runs on CompiledModel GPU. Outputs alpha matte for clean foreground extraction.

Converted via **litert-torch** from [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4). Output is sigmoid-activated (0-1 mask), no post-processing needed.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [rmbg14.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/rmbg14.tflite) | 176 MB | Float32 [1, 3, 1024, 1024] NCHW | Float32 [1, 1, 1024, 1024] | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) | [bria-rmbg-1.4](https://huggingface.co/briaai/RMBG-1.4) | [rmbg/](rmbg/) |

**Preprocessing**: RGB normalized as `(pixel/255 - 0.5)`. NCHW planar layout.

### ormbg (open, Apache-2.0)

[ormbg](https://huggingface.co/schirrmacher/ormbg): a fully **open, Apache-2.0** background-removal model (an ISNet trained for photorealistic subject cut-out) — the permissively-licensed alternative to the non-commercial RMBG-1.4. Pure CNN, fully on CompiledModel GPU — 246 ms per 1024² frame on a Pixel 8a (2026-09-05, run + readback, thermal status 0; the “~10 ms” quoted here earlier timed only the asynchronous `run()`).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [ormbg.tflite](https://huggingface.co/litert-community/ormbg-LiteRT) | 176 MB | Float32 [1, 3, 1024, 1024] NCHW (RGB, /255) | Float32 [1, 1, 1024, 1024] alpha | [schirrmacher/ormbg](https://huggingface.co/schirrmacher/ormbg) | [Apache-2.0](https://huggingface.co/schirrmacher/ormbg) | [ormbg/](ormbg/) |

**Preprocessing**: RGB, `x / 255` (no mean/std). **Output**: raw alpha matte — min-max normalize per frame before compositing.

**Add to your app**: [ormbg/INTEGRATION.md](ormbg/INTEGRATION.md) — one Gradle line, one drop-in Kotlin file, the model download with its checksum, and the on-device check with its expected values ([`ormbg/recipe.json`](ormbg/recipe.json) carries the same facts for agents).

### DIS (IS-Net, general-use)

[DIS](https://github.com/xuebinqin/DIS) (ECCV 2022): high-accuracy **dichotomous image segmentation** — cuts out the main object with fine structure detail (thin stems, petals, wires) for e-commerce product photos and graphics. IS-Net, fully on CompiledModel GPU, ~11 ms/frame on a Pixel 8a.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| DIS (IS-Net general-use) | [dis.tflite](https://huggingface.co/litert-community/DIS-ISNet-LiteRT) | 176 MB | Float32 [1, 3, 1024, 1024] NCHW (RGB, x/255−0.5) | Float32 [1, 1, 1024, 1024] alpha | [xuebinqin/DIS](https://github.com/xuebinqin/DIS) | [Apache-2.0](https://github.com/xuebinqin/DIS) | [dis/](dis/) |

**Preprocessing**: RGB, resize 1024×1024, `x/255 − 0.5`, NCHW. **Output**: sigmoid alpha (0–1).

**Conversion** (`dis/scripts/build_dis.py`, litert-torch): pure CNN → fully GPU-compatible (**247/247 nodes on the delegate, 1 partition**; device max|diff| 0.00034, ~11 ms) with one defensive patch — `align_corners=False`. CPU-exact vs PyTorch (max|diff| 0.0).

**Sample app**: [dis/](dis/) — live camera → DIS GPU → high-precision cutout.

**Conversion** (`ormbg/scripts/build_ormbg.py`, litert-torch): pure CNN → fully GPU-compatible (**246/246 nodes on the delegate, 1 partition**; device corr 0.999881; 246 ms/frame on a Pixel 8a, see [ormbg/INTEGRATION.md](ormbg/INTEGRATION.md)) with one defensive patch — `align_corners=True` → `False` on the bilinear upsamples. CPU-exact vs PyTorch (corr 0.9999999999).

**Output format**: Sigmoid mask (0-1). Apply as alpha channel to original image for transparent background.

# Portrait Matting

### MODNet (trimap-free)

Real-time **portrait matting** running fully on the LiteRT `CompiledModel` GPU. [MODNet](https://arxiv.org/abs/2011.11961) (AAAI 2022) predicts a **soft alpha matte** for a person — no trimap, no green screen — for background blur/replace (video calls, virtual backgrounds). ~79 ms/frame on a Pixel 8a. Distinct from RMBG background removal: MODNet targets soft human alpha (hair detail).

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| MODNet | [modnet.tflite](https://huggingface.co/litert-community/MODNet-LiteRT) | 26 MB | Float32 [1, 3, 512, 512] NCHW ([-1,1]) | Float32 [1, 1, 512, 512] alpha | [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet) | [Apache-2.0](https://github.com/ZHKKKe/MODNet/blob/master/LICENSE) | [modnet/](modnet/) |

**Preprocessing**: RGB, resize 512×512, normalize to [-1,1] (`(pixel/255 - 0.5)/0.5`), NCHW. **Output**: soft alpha matte 0–1; composite `fg·α + bg·(1-α)`.

**Conversion** (`modnet/scripts/build_modnet.py`, litert-torch): pure CNN (MobileNetV2 backbone), 2 re-authoring patches → fully GPU-compatible (**0 tensors of rank > 4, 0 banned ops**): (1) SE block `Linear`→`1×1 conv` (the 2D-reshape confuses NCHW↔NHWC), (2) **fp16-safe hierarchical-mean InstanceNorm** — MODNet's IBNorm runs InstanceNorm over up to 512² spatial, whose variance `sum(dd²)` overflows fp16 on Mali (matte degrades, corr 0.94); computing the mean via a cascade of `/2` avg-pools (magnitude-bounded, exact) restores GPU corr **0.99994** with clean edges. CPU-exact vs PyTorch (corr 0.99999999999).

**Sample app**: [modnet/](modnet/) — live camera → MODNet GPU → foreground composited over a replaceable background (tap to change).

# Inpainting

### LaMa-Dilated

LaMa-Dilated: Large Mask Inpainting with dilated convolutions. Draw a mask over unwanted objects and the model fills in the region naturally. Based on [LaMa](https://github.com/advimman/lama) with FFT blocks replaced by dilated convolutions for GPU compatibility.

Pre-converted TFLite from [Qualcomm AI Hub](https://aihub.qualcomm.com/models/lama_dilated). Pure CNN, 361 ops, all GPU-native.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [lama_dilated.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/lama_dilated.tflite) | 174 MB | Float32 [1, 512, 512, 3] + [1, 512, 512, 1] NHWC | Float32 [1, 512, 512, 3] NHWC | [advimman/lama](https://github.com/advimman/lama) | [Apache-2.0](https://github.com/advimman/lama/blob/main/LICENSE) | [lama/](lama/) |

**Preprocessing**: Image RGB normalized to 0-1 (divide by 255). Mask is single channel 0-1 (1 = area to inpaint).

**Sample app**: [lama/](lama/) — Image picker + finger drawing mask + inpainting with before/after toggle.

### MI-GAN (mobile inpainting / object removal)

[MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) (Picsart AI Research, **ICCV 2023**, MIT): a "magic eraser" — paint over an object and it is removed and inpainted. A mobile-designed StyleGAN-style generator (separable convs, nearest-upsample, **no norm**) — far smaller/faster than LaMa above. Verified **fully on the GPU** (`509/509` LITERT_CL on a Pixel 8a, **~6 ms** at 512×512, device-vs-PyTorch corr **0.99998**, **16.3 MB** fp16).

Converted via **litert-torch** with **no re-authoring** — the inference generator is already GPU-clean (depthwise-separable conv, `nn.Upsample(nearest)` + FIR-filter grouped conv, leaky-ReLU clamp → `MAXIMUM`/`MINIMUM`, no normalization). The FFT-free, norm-free generator option.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [migan_fp16.tflite](https://huggingface.co/litert-community/MI-GAN-512-Places2-LiteRT) | 16.3 MB | Float32 [1, 4, 512, 512] NCHW (`concat(mask−0.5, rgb·mask)`) | Float32 [1, 3, 512, 512] ([−1,1]) | [Picsart-AI-Research/MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN) | [MIT](https://github.com/Picsart-AI-Research/MI-GAN/blob/main/LICENSE) | [migan/](migan/) |

**I/O**: input `concat(mask−0.5, rgb·mask)` (rgb ∈ [−1,1], mask = 1 keep / 0 erase); composite back as `rgb·mask + out·(1−mask)`. **Preprocessing**: center-crop, resize 512×512.

**Sample app**: [migan/](migan/) — image picker + finger-paint mask + on-device erase.

# Zero-Shot Classification

### CLIP ViT-B/32

CLIP: Zero-shot image classification using OpenAI's CLIP ViT-B/32 image encoder with pre-computed text embeddings. Classify any image into 96 diverse labels without task-specific training.

Converted via **litert-torch** (ViT architecture). Text embeddings pre-computed with prompt template "a photo of a {label}".

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Image Encoder | [clip_image_encoder.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/clip_image_encoder.tflite) | 352 MB | Float32 [1, 3, 224, 224] NCHW | Float32 [1, 512] | CompiledModel GPU |
| Text Embeddings | [text_embeddings.bin](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/text_embeddings.bin) | 192 KB | — | Float32 [96, 512] | Pre-computed |

**Preprocessing**: RGB with CLIP normalization (mean=[122.77, 116.75, 104.09], std=[68.50, 66.63, 70.32]). Center-crop to square, resize to 224x224. NCHW planar layout.

**Classification**: Cosine similarity between image embedding and text embeddings → softmax with temperature 100.

**Sample app**: [clip/](clip/) — Image picker + top-10 classification results with confidence bars.

**Original project**: [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip) | [MIT](https://github.com/mlfoundations/open_clip/blob/main/LICENSE)

### Places365 ResNet18 (scene recognition)

ResNet18 trained on [Places365](http://places2.csail.mit.edu/) (CSAILVision, MIT): **scene/place recognition** across **365 categories** (beach, kitchen, forest, office, restaurant, …) — a distinct task from object classification (it answers *what kind of place* a photo is). Pure CNN → runs **fully on the GPU** (`61/61` LITERT_CL on a Pixel 8a, **~2 ms**, fp16 **22.8 MB**, device-vs-PyTorch corr **1.0**, top-1 match).

Converted via **litert-torch** with two numerically-exact re-authorings: the global `AdaptiveAvgPool2d(1)` → `mean(3).mean(2)`, and the ResNet stem `MaxPool2d(3,s2,p1)` → **zero-pad + valid max-pool** (PyTorch's max-pool pads with `-inf` → a `PADV2` the Mali delegate won't delegate; since the pool follows a ReLU, a 0-pad is exactly equivalent and emits a delegatable `PAD`).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [places_fp16.tflite](https://huggingface.co/litert-community/Places365-ResNet18-LiteRT) | 22.8 MB | Float32 [1, 3, 224, 224] NCHW | Logits [1, 365] | [CSAILVision/places365](https://github.com/CSAILVision/places365) | [MIT](https://github.com/CSAILVision/places365/blob/master/LICENSE) | [places365/](places365/) |

**Preprocessing**: center-crop, resize to 224×224, /255, ImageNet mean/std, NCHW. Output 365-class scene logits; softmax + argmax for top-k.

**Sample app**: [places365/](places365/) — image picker + top-5 scene categories.

# Dense Feature Visualization

### DINOv2 ViT-S/14

Run the self-supervised [DINOv2](https://github.com/facebookresearch/dinov2) ViT-S/14 backbone fully on the LiteRT `CompiledModel` GPU and visualize its **dense patch features** — a top-3 PCA of the tokens mapped to RGB. Semantically similar patches (object parts vs background) land near each other in feature space, so they share a color and the object "pops out" with no labels or segmentation. The first self-supervised-backbone / feature-visualization demo in the zoo.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| DINOv2 ViT-S/14 | [dinov2_s_fp16.tflite](https://huggingface.co/litert-community/DINOv2-ViT-S14-LiteRT) | 45 MB | Float32 [1, 3, 448, 448] NCHW (ImageNet-norm) | Float32 [1, 1024, 384] patch tokens | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | [Apache-2.0](https://github.com/facebookresearch/dinov2/blob/main/LICENSE) | [dinov2/](dinov2/) |

**Preprocessing**: resize 448×448, ImageNet normalization, NCHW. **Decode (host-side)**: top-3 PCA of the 1024×384 token matrix (power iteration on the 384×384 covariance) → per-patch RGB → upscaled overlay.

**Conversion** (`dinov2/scripts/build_dinov2.py`, litert-torch): the proven ViT recipes — fused-qkv attention decomposed to 4D `[1,heads,N,d]` (C12), **SafeLayerNorm** (deviation scaled by 1/64 before squaring so the fp16 variance doesn't overflow on DINOv2's massive activations), **LayerScale** (`ls1`/`ls2`) baked into the projections, and **tanh-GELU** (`0.5x(1+tanh(…))`) — the sigmoid-GELU approximation drifts to feature corr 0.968 over 12 blocks, tanh → 0.99999. The pos_embed is baked at a fixed 448 grid by timm at model creation, so there is no runtime interpolation (no `GATHER_ND`). Result: **864/864 nodes on the delegate, 1 partition**, ~8 ms; device fp16 patch features vs desktop fp32 corr 0.996.

**Sample app**: [dinov2/](dinov2/) — pick a photo → image and its DINOv2 feature-PCA side by side.

# Surface Normal Estimation

### DSINE

DSINE (CVPR 2024): Per-pixel surface normal estimation from a single image. Outputs unit normal vectors visualized as RGB color map. Uses EfficientNet-B5 encoder with a custom decoder incorporating camera ray direction encoding.

Converted via **litert-torch** with encoder + decoder initial prediction only (ConvGRU iterative refinement skipped for TFLite compatibility). Additional patches: GroupNorm → 4D manual ops, Conv2d_WS weights baked, F.normalize replaced.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [dsine.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/dsine.tflite) | 282 MB | Float32 [1, 3, 480, 640] NCHW | Float32 [1, 3, 480, 640] | [baegwangbin/DSINE](https://github.com/baegwangbin/DSINE) | [MIT](https://github.com/baegwangbin/DSINE/blob/main/LICENSE) | [dsine/](dsine/) |

**Preprocessing**: RGB with ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]). NCHW planar layout.

**Output format**: `[1, 3, 480, 640]` — unit normal vectors (X, Y, Z) in [-1, 1]. Visualize as `RGB = (normal + 1) / 2 * 255`.

# Speech Recognition

### Parakeet (FastConformer-CTC)

NVIDIA Parakeet (`parakeet-tdt_ctc-110m`, the CTC branch): the 17-layer FastConformer encoder + CTC head run **fully on the LiteRT CompiledModel GPU** on a Pixel 8a — the first big global-attention transformer in this zoo to survive the Mali fp16 path end to end. On-device transcript matches PyTorch exactly (real-frame logits corr 0.99997), 3105/3105 ops on LITERT_CL (1 partition), ~330 ms GPU + ~70 ms host mel ≈ 0.4 s end-to-end per 16 s window (device-app measured).

Converted via **litert-torch**: RelPositionMultiHeadAttention re-authored as manual ≤4D matmuls, GLU→`a·sigmoid(b)`, masking folded into a GPU-clean additive attention bias for the fixed window, CTC `ConvASRDecoder` fused into the graph. Key fix: the subsampling front-end emits very large pre-norm activations (|x|≈7000), so the LayerNorm variance is reduced entirely in a down-scaled domain (never rebuilding the large variance, which overflows fp16 on Mali → blank output).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Encoder + CTC | `parakeet_ship_fp16.tflite` (build: [`parakeet/scripts/build_parakeet_ship.py`](parakeet/scripts/build_parakeet_ship.py); not on Hugging Face) | 226 MB | mel [1, 80, 1601] + frame mask [1, 201] | CTC logits [1, 201, 1025] | CompiledModel GPU |

**Preprocessing**: 16 kHz mono → NeMo log-mel (80 bins, preemphasis 0.97, 512-pt FFT, slaney filterbank, per-feature norm), computed in Kotlin. Audio up to 16 s is padded to the fixed window.

**Decoding**: greedy CTC (drop blank + repeats) + SentencePiece detokenize (1024 pieces), on the host.

**Sample app**: [parakeet/](parakeet/) — Microphone recording + bundled sample + transcription display.

**Original project**: [NVIDIA NeMo / parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)

### Whisper-tiny

Whisper: OpenAI's speech recognition model running on-device. First implementation with LiteRT GPU-accelerated encoder. Supports microphone recording and audio file input with 10 language options.

Encoder converted via **litert-torch** with SigmoidGELU patch. Decoder exported to ONNX with manual attention (SDPA disabled for ONNX compatibility). No KV-cache — acceptable for tiny's 4 decoder layers. Mel spectrogram computed in pure Kotlin (FFT + filterbank).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Encoder | [whisper_encoder.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/whisper_encoder.tflite) | 33 MB | Float32 [1, 80, 3000] | Float32 [1, 1500, 384] | CompiledModel GPU |
| Decoder | [whisper_decoder.onnx](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/whisper_decoder.onnx) | 199 MB | Tokens [1, seq] int64 + Audio [1, 1500, 384] | Logits [1, seq, 51865] | ONNX Runtime CPU |

**Preprocessing**: 16kHz mono audio → log-mel spectrogram (80 bins, 3000 frames). Mel computation in Kotlin with Cooley-Tukey FFT.

**Decoding**: Autoregressive greedy decoding. Prompt: `[SOT, language, transcribe, no_timestamps]`. Max 224 tokens.

**Sample app**: [whisper/](whisper/) — Microphone recording + audio file picker + language selector + transcription display.

**Original project**: [openai/whisper](https://github.com/openai/whisper) | [MIT](https://github.com/openai/whisper/blob/main/LICENSE)

### wav2vec2-CTC (fully-GPU, single-pass)

[wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) (Facebook, Apache-2.0) running **fully on the CompiledModel GPU**. Unlike Whisper's encoder–decoder, the **CTC** head needs **no autoregressive decoder** — it's one GPU graph, a **single forward pass** (`997/997` LITERT_CL on a Pixel 8a, **~22 ms** for a 10 s clip, device-vs-PyTorch corr **0.99998**, **exact** transcription). CTC greedy decode runs on the host. **Zero FFT** — raw 16 kHz waveform → 1D-conv feature extractor → 12-layer transformer → CTC head.

Re-authorings (all numerically-equivalent): GELU → tanh-GELU; feature-extractor `GroupNorm` → 4D reshape `(B,G,C//G,T)` mean/var (kills `GATHER_ND`; wav2vec2's GroupNorm is per-channel-over-time, so fp16-precise on Mali — unlike a `GroupNorm(1)` joint reduction, which fp16-walls); fold the `pos_conv` weight-norm; bidirectional mask → None.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| wav2vec2-CTC | `w2v2_ctc_fp16.tflite` (build: [`asr/scripts/build_w2v2_ctc.py`](asr/scripts/build_w2v2_ctc.py); not on Hugging Face, where [litert-community/wav2vec2-base-960h-LiteRT](https://huggingface.co/litert-community/wav2vec2-base-960h-LiteRT) holds the 2-graph 16 s build) | 190 MB FP16 | waveform [1, 160000] @ 16 kHz | logits [1, 499, 32] | CompiledModel GPU |

**Preprocessing**: mono 16 kHz, zero-mean / unit-variance, padded/truncated to 10 s. **Decoding**: CTC greedy (argmax per frame → collapse repeats → drop blanks) in Kotlin.

**Sample app**: [asr/](asr/) — "Hold to Talk" mic + bundled sample clip + transcription display.

**Original project**: [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h) | [Apache-2.0](https://github.com/facebookresearch/fairseq/blob/main/LICENSE)

# Text-to-Speech

### Kokoro-82M

Kokoro: 82M parameter neural TTS based on StyleTTS2. Bilingual English / Japanese with 5 bundled voices, 24 kHz mono output, single ONNX graph (no model splitting). Pixel 8a CPU achieves **RTF 0.60** (3.9 s of audio synthesized in 2.4 s) — comfortably realtime.

Runs on **ONNX Runtime with NNAPI EP fallback to XNNPACK CPU**. Phonemization is pure Kotlin/Java (no NDK). **English** is robust to free-form input: numbers / currency / symbols are normalized to words ("$42.99" → "forty two dollars and ninety nine cents"), in-dictionary words use the CMU Pronouncing Dictionary (126k entries, ARPABET → Misaki IPA, bit-identical to misaki), and **out-of-dictionary words (names, brands, new words) fall back to a neural G2P** ([DeepPhonemizer](https://github.com/as-ideas/DeepPhonemizer), MIT) instead of being dropped — so nothing goes silent. **Japanese** uses the kuromoji-ipadic morphological analyzer with katakana → IPA lookup (yōon and long vowel handling).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| TTS | [model_fp16.onnx](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_fp16.onnx) | 163 MB | input_ids [1, seq] int64 + style [1, 256] + speed [1] | waveform [1, samples] @ 24 kHz | ONNX Runtime |
| Voices | [voices/*.bin](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/main/voices) | 510 KB each | — | Style vectors [N, 1, 256] | — |
| English G2P (OOV) | [dp_g2p_litert.tflite](https://huggingface.co/mlboydaisuke/Kokoro-G2P-en-US-LiteRT/resolve/main/dp_g2p_litert.tflite) | 51 MB FP32 | text [1, 96] float (char ids, 0-padded) | logits [1, 96, 42] (ARPABET) | LiteRT CompiledModel (CPU) |

**Bundled voices**: af_heart, am_michael, bf_emma (English), jf_alpha, jm_kumo (Japanese). Add more from [the HF voices folder](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/main/voices).

**Phonemizer assets**: `cmudict.txt` (3.3 MB plain text, generated by `scripts/build_cmudict.py`), `kokoro_vocab.json` (IPA → Kokoro token IDs), and `dp_g2p_litert.tflite` (neural OOV G2P on **LiteRT**, drop into `app/src/main/assets/`; download from [Hugging Face](https://huggingface.co/mlboydaisuke/Kokoro-G2P-en-US-LiteRT) or build with `scripts/convert_dp_g2p_litert.py`). The neural model is optional — without it the app degrades to CMU + normalization. It runs on the **LiteRT CompiledModel CPU** accelerator, using a static `[1, 96]` graph with an in-graph padding mask (the fixed-shape design that suits edge runtimes) and a fused-QKV attention layout that fits the CPU path.

**Sample app**: [kokoro/](kokoro/) — Free-form text input with auto-language detection, voice picker, preset phrase fallback, AudioTrack PCM_FLOAT playback.

**Original project**: [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | [Apache-2.0](https://huggingface.co/hexgrad/Kokoro-82M)

### Matcha-TTS

Matcha-TTS (LJSpeech): conditional flow-matching acoustic model + **HiFi-GAN time-domain vocoder**. This is the **FFT-free** TTS option — there is **no FFT/iSTFT anywhere** in the synthesis path (spectral vocoders like Kokoro/Vocos are blocked on the missing ML Drift FFT kernel). 22.05 kHz output. All three graphs convert **GPU-clean** (parity 1.0); on the Pixel 8a the text encoder + vocoder run on the GPU and the CFM decoder runs on the **CPU** (a Mali ML Drift transformer-fusion bug — see the matcha/ README), keeping the pipeline realtime (RTF ~0.8). The Euler ODE loop, duration/length-regulator and embedding run host-side.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Text encoder | [matcha_textenc_fp16.tflite](https://huggingface.co/litert-community/Matcha-TTS) | 15 MB | emb [1,256,192] + mask [1,1,256] | mu [1,80,256] + logw [1,1,256] | CompiledModel GPU |
| CFM decoder | [matcha_decoder_fp16.tflite](https://huggingface.co/litert-community/Matcha-TTS) | 23 MB | x,mu [1,80,512] + t_sin [1,160] + mask [1,1,512] | v [1,80,512] | CompiledModel CPU |
| HiFi-GAN vocoder | [matcha_vocoder_fp16.tflite](https://huggingface.co/litert-community/Matcha-TTS) | 29 MB | mel [1,80,512] | wav [1,1,131072] | CompiledModel GPU |
| English G2P | [dp_g2p_matcha_fp16.tflite](https://huggingface.co/litert-community/Matcha-TTS) | 26 MB | text [1,96] float (char ids) | logits [1,96,64] (IPA) | CompiledModel CPU |

**Fixed shapes** (`MAX_TEXT=256` phonemes, `MAX_MEL=512` frames ≈ 5.9 s); a **runtime float mask** makes padded positions a no-op (additive attention bias), so one compiled graph handles any length without recompiling.

**G2P (espeak-free)**: Matcha-LJSpeech is trained on espeak en-us IPA, but espeak is GPL. The clean replacement is a hybrid (same shape as kokoro's): a **275k-entry espeak-IPA dictionary** (from [OpenPhonemizer](https://github.com/NeuralVox/OpenPhonemizer), Clear BSD) as primary, with [DeepPhonemizer](https://github.com/as-ideas/DeepPhonemizer) (MIT, espeak-IPA checkpoint) on **LiteRT CompiledModel CPU** for out-of-dictionary words. Output IPA maps 1:1 onto the keithito 178-symbol set.

**Conversion** (litert-torch): `GroupNorm → 4D`, `Mish → SELECT-free softplus`, `ConvTranspose1d → ZeroStuffConvT1d` (no `TRANSPOSE_CONV`), diffusers `Attention → manual additive-masked` (mask is a runtime input — decoder adds the raw 0/1 mask = `AttnProcessor2_0`'s soft bias, text-enc adds `(mask-1)·1e4`), half-res mask via reshape-decimate (a step-2 slice → `GATHER_ND`), time embedding host-side (weight-free sin/cos) with `time_mlp` on GPU. Per-graph tflite-vs-torch corr 1.000000; end-to-end waveform corr ≥0.99. See [matcha/scripts/build_matcha.py](matcha/scripts/build_matcha.py) and [GPU Compatibility Notes](#gpu-compatibility-notes).

**Sample app**: [matcha/](matcha/) — type text, synthesize on the GPU, AudioTrack PCM_FLOAT playback.

**Original project**: [shivammehta25/Matcha-TTS](https://github.com/shivammehta25/Matcha-TTS) | [MIT](https://github.com/shivammehta25/Matcha-TTS/blob/main/LICENSE)

### EMA Lightning (Turkish TTS, 8.6M)

EMA Lightning: a 5.6M flow-matching DiT distilled to **four steps** + a 3.0M **HiFi-GAN** decoder, one Turkish voice, 48 kHz (the author reports 0.92 % WER on Freya-TR-Eval). Four static-shape graphs, each file holding every length bucket as a **signature** (one copy of the weights); the integer bookkeeping (word timeline, aligner window, decoder masks, the four Euler steps) runs on the host.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Text encoder | [ema_text_multi_fp32.tflite](https://huggingface.co/litert-community/EMA-Lightning-LiteRT) | 4.9 MB | ids i32 [1,L] + mask [1,L], L ∈ {32,64,128,256} | h [1,L,224] + frames per letter [1,L] | CompiledModel CPU |
| Aligner | [ema_align_multi_fp32.tflite](https://huggingface.co/litert-community/EMA-Lightning-LiteRT) | 0.7 MB | h, letter / frame positions, window [1,1,T,L] | cond [1,T,224] | CompiledModel CPU |
| DiT step (×4) | [ema_step_multi_fp32.tflite](https://huggingface.co/litert-community/EMA-Lightning-LiteRT) | 15.3 MB | x [1,T,64] + cond + step vectors, T ∈ {48,…,512} | v [1,T,64] | CompiledModel CPU |
| HiFi-GAN decoder | [ema_decoder_multi_fp16.tflite](https://huggingface.co/litert-community/EMA-Lightning-LiteRT) | 6.4 MB | z [1,64,P] + 7 length masks, P ∈ {48,120} | wav [1,P·1920] | CompiledModel GPU (fp16) |

**Measured** (Galaxy S26, LiteRT 2.2.0, 2026-10-11, rested timed runs): text 0.7 ms · aligner 0.2 ms · one DiT step 2.5 ms (CPU) · decoder 14.6 ms per 1.9 s window, 31 ms per 4.8 s window (GPU fp16). One 3.5 s sentence: 56.5 ms, first audio 25.5 ms; the sample's own screen for a 2.4 s sentence: 49 ms, first audio 33 ms.

**Conversion** (litert-torch 0.9.4): `ConvTranspose1d(k 10, s 5, p 2)` as VALID + crop; the aligner's `expand` replaced by a broadcast through the RoPE multiply; the ConvNeXt layer scale folded into the following linear; one DiT step per graph (an unrolled 4-step graph duplicates the weights in the file). Dynamic int8 fails parity on the distilled DiT (the whole set stays fp32 / fp16).

**Sample app**: [ema-lightning/](ema-lightning/) — type Turkish, tap Speak, hear it (the graphs download once from the Hub). Numbers and abbreviations must be written out in words: the package's Rust normalizer is not in the app.

**Original project**: [canberkkkkkk/ema-lightning](https://huggingface.co/canberkkkkkk/ema-lightning) · [canberk7/ema-lightning](https://github.com/canberk7/ema-lightning) | Apache-2.0

### Dia2-1B (dialogue)

Dia2-1B: two-speaker **dialogue** TTS built as a Moshi-style **RQ-Transformer** — the first dialogue TTS and the first RQ-Transformer in this zoo. Once per 12.5 Hz frame a 30-layer *temporal* transformer emits a word-timing action plus Mimi codebook 0; a 3-layer *depformer* then autoregressively fills the remaining 31 codebooks for that same frame. Mimi (32 quantizers) decodes the codes to 24 kHz audio.

All graphs run on **CPU (fp32)**: the Mali ML Drift delegate rejects the LMs' KV-step `FULLY_CONNECTED` weight shapes, and fp16 collapses these deep stacks on ARM XNNPACK. The KV caches, RoPE, embedding sums, depformer projections and all sampling are host-side Kotlin; the graphs are pure step functions. Classifier-free guidance (`cfg_scale = 2.0`) runs a second, unconditional branch each frame, so a frame costs 2 temporal steps and 2x31 depformer stages.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Temporal transformer | dia2_temporal_fp32.tflite | 3.0 GB | emb [1,1,1024] + RoPE cos/sin + mask + packed KV | hidden [1,1,1024], action [1,1,2], cb0 [1,1,2050], new KV | LiteRT CompiledModel (CPU) |
| Depformer x3 | dia2_depformer_wi{0,1,2}_fp32.tflite | 164 MB each | dep_in [1,1,1024] + RoPE + mask + packed KV | hidden [1,1,1024], new KV | LiteRT CompiledModel (CPU) |
| Mimi RVQ decode | dia2_mimi_dequant.tflite | 68 MB | codes [1,32,1] float | latent [1,512,1] | LiteRT CompiledModel (CPU) |
| Mimi decoder | dia2_mimi_decode_t256.tflite | 164 MB | latent [1,512,256] | audio [1,1,491520] @ 24 kHz | LiteRT CompiledModel (CPU) |

**Three things that are easy to get wrong.** (1) Both text streams carry **real word tokens**, not new-word/pad markers: on a new word the main stream emits the word's first token while the second stream emits `NEW_WORD`, and during the padding frames that follow, the main stream drains the rest of the word while the second stream drains a two-word lookahead. (2) Each codebook lags the aligned timeline by a **delay** (16 frames for cb0, 18 for the rest) that must be undone before decoding, or the audio comes out muffled. (3) Mimi's decode path is upsample -> **causal** decoder transformer -> SEANet, so its receptive field is unbounded; decoding in chunks costs ~13% relative error, while one 256-frame window with a zeroed tail is exact (corr **0.999999**).

**The speaker is sampled.** With no voice prefix Dia2 draws a new speaker every run (median F0 wanders over a ~120 Hz range); classifier-free guidance does not fix that, it only steadies levels. The model's own remedy is a **voice prefix**, which normally needs Whisper word timings and a Mimi *encoder*. Both are host-only, so `scripts/bake_prefix.py` precomputes the prompt offline into a 13 kB JSON (aligned Mimi codes, `new_word_steps`, prefix entries); on device only the warm-up runs, replaying the prompt through the temporal transformer to prime both KV caches. On-device the speakers then track their prompts (S1 214 Hz / S2 114 Hz against prompts of 247 Hz / 88 Hz).

A 4-second utterance takes ~190 s on a Pixel 8a and peaks at ~4.6 GB RSS — close other apps.

**Sample app**: [dia2/](dia2/) — type a `[S1]`/`[S2]` script, generate, AudioTrack playback.

**Original project**: [nari-labs/Dia2-1B](https://huggingface.co/nari-labs/Dia2-1B) | [Apache-2.0](https://huggingface.co/nari-labs/Dia2-1B)

### VibeVoice-Realtime-0.5B

VibeVoice-Realtime-0.5B (Microsoft): a **streaming, autoregressive next-token-diffusion** TTS — the first streaming AR-diffusion TTS and the first **real-attention autoregressive decoder with an on-device KV cache** in this zoo. The 24-layer Qwen2.5-0.5B backbone is split into a 4-layer text LM and a 20-layer TTS LM; each token, the TTS LM's hidden state conditions a 4-layer DDPM head that a 5-step DPM-Solver++ loop denoises into a 64-d acoustic latent, which a convolutional **σ-VAE decoder** turns into 24 kHz audio. **FFT-free** (the σ-VAE is all `Conv1d`, like the DAC codec). Runs **hybrid GPU/CPU** by device-verified placement: the diffusion head runs on the ML Drift GPU, while the two LMs and the σ-VAE decoder run as **fp32 graphs on CPU** — the LMs because Mali rejects their KV-step `FULLY_CONNECTED` shape (and fp16 collapses the 20-layer stack on ARM XNNPACK), the decoder because ML Drift **miscomputes** it (a graph-assembly buffer/scheduling bug: single-output probes show every op — conv, norm, depthwise, FFN — is bit-exact on GPU, but the assembled ConvNeXt block is wrong; identical on OpenCL/OpenGL and at fp32 — no model-side workaround). The two LMs keep their KV cache **host-side** as a packed `[1, L·nkv, Pmax, 64]` tensor fed in/out each step (the ML-Drift-safe "state as graph I/O" pattern); the voice is a precomputed prompt KV cache.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Base text LM (4L) | build via [vibevoice/scripts](vibevoice/) | 239 MB | x [1,1,896] + cos,sin [1,1,1,64] + mask [1,1,1,129] + pk,pv [1,8,128,64] | hidden [1,1,896] + k,v [1,8,1,64] | CompiledModel CPU (fp32) |
| TTS LM (20L) | build via [vibevoice/scripts](vibevoice/) | 1193 MB | x [1,1,896] + cos,sin [1,1,1,64] + mask [1,1,1,385] + pk,pv [1,40,384,64] | hidden [1,1,896] + k,v [1,40,1,64] | CompiledModel CPU (fp32) |
| Diffusion head | build via [vibevoice/scripts](vibevoice/) | 84 MB | noisy [1,64] + t_freq [1,256] + cond [1,896] | v [1,64] | CompiledModel GPU |
| σ-VAE decoder | build via [vibevoice/scripts](vibevoice/) | 1378 MB | latent [1,64,128] | wav [1,1,409600] @ 24 kHz | CompiledModel CPU (fp32) |

**Conversion** (litert-torch): token embedding is `GATHER` → host lookup from an mmapped fp16 table; the autoregressive KV cache is packed 4D (all layers on dim 1) with the current token **concatenated at the tail** + an additive mask over the padding slots (no in-graph scatter, keys stored post-RoPE); `scaled_dot_product_attention` → manual matmul + softmax, GQA (14 Q / 2 KV) expanded by `cat`; RoPE cos/sin fed per step from the host; `RMSNorm` → max-normalized safe form; σ-VAE `ConvTranspose1d` → `ZeroStuffConvT1d` (no `TRANSPOSE_CONV`), ConvNeXt GELU → tanh-GELU; diffusion-head sinusoidal timestep on the host, `chunk` → slicing (no `SPLIT`). Per-graph tflite-vs-torch corr 1.0; the decoder reproduces reference audio from real latents at corr 1.0. See [vibevoice/README.md](vibevoice/README.md) and [GPU Compatibility Notes](#gpu-compatibility-notes).

**Sample app**: [vibevoice/](vibevoice/) — type text, synthesize on-device, AudioTrack PCM_FLOAT playback. The voice is a bundled preset (`en-Emma_woman`); the realtime checkpoint is decoder-only, so voices are exported offline (not cloned on-device).

**Original project**: [microsoft/VibeVoice-Realtime-0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B) | [MIT](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B)

### Pocket TTS (Kyutai)

Pocket TTS (Kyutai, ~100M): a **flow-matching LM over continuous 32-dim Mimi latents** — per 12.5 Hz frame a 6-layer/1024-wide transformer conditions an AdaLN MLP flow head that turns one Gaussian draw into the next latent (LSD, **1 step** — no diffusion loop), and a 20M quantizer-free tiny Mimi (×16 ConvTranspose upsample + 2-layer transformer + SEANet) decodes to 24 kHz. **FFT-free**: the 100M language model, the flow head and the SEANet vocoder all run on the GPU — with LiteRT 2.1.6 every graph delegates every node (`LITERT_CL`) on both a Snapdragon SM8850 (Adreno, **4.3–5.0× real-time** — 8.2 s of speech in 1.63 s, decode included, all-GPU placement) and a Pixel 8a (Mali-G715, **~1.0× real-time**; the gap is per-step KV-upload + dispatch overhead, not arithmetic — hence the app runs the step and flow head **fused into one graph with a single output tensor**, one invocation and one readback per frame). The one exception: the tiny 2-layer **Mimi decoder transformer ships on CPU** — its Mali GPU output is audibly degraded (voicing HNR 0.9 dB vs 2.8 dB on CPU = the fp32 reference; GPU FP32 precision does not fix it — the same decoder-transformer behavior the mimi/ module documents), and it is 7 small calls per utterance (~2% of runtime). The KV cache is host-side packed 4D (the VibeVoice/dia2 pattern); the voice is a precomputed prompt KV state (6 CC-BY/CC0 voices bundled; Whisper-transcribing the on-device WAVs reproduces the input text on both devices).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Fused frame (flow-LM step + head) | [Pocket-TTS-LiteRT](https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT) | 169 MB fp16 | emb [1,1,1024] + cos,sin [1,1,1,64] + mask [1,16,1,513] + pk,pv [1,96,512,64] + noise [1,32] | [1,12321] = eos ∣ latent ∣ k ∣ v | CompiledModel GPU |
| Mimi dec transformer | [Pocket-TTS-LiteRT](https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT) | 17 MB fp16 | lat [1,65,32] (slot 0 = previous frame) | feat [1,512,1024] | CompiledModel CPU |
| Mimi SEANet decoder | [Pocket-TTS-LiteRT](https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT) | 11 MB fp16 | feat [1,512,4096] | wav [1,1,491520] @ 24 kHz | CompiledModel GPU |
| Split step + flow head (reference) | [Pocket-TTS-LiteRT](https://huggingface.co/mlboydaisuke/Pocket-TTS-LiteRT) | 151 + 18 MB fp16 | as fused, cond [1,1024] exposed | cond + eos + k,v; latent | CompiledModel GPU |

**Conversion** (litert-torch): interleaved RoPE **de-interleaved by baking a row permutation into the QKV projection** (bit-exact — q·k is permutation-invariant), host cos/sin per step; packed KV with tail-concat + additive mask; erf-GELU → **fitted odd tanh-polynomial** (max err 7.1e-5, ~15× closer than tanh-GELU, which measurably shifted latents); the two LSD time embeddings (s=0, t=1) are constants folded into the flow head's cond bias; Mimi decoded in **64-frame blocks overlapping 32** because the 2-layer sliding-window (250) attention stacks to a 498-position receptive field — a single-window overlap is subtly wrong; the ×16 upsample gets the previous latent frame as an explicit input slot (neutral latent `−mean/std` = "no frame"); SEANet one-shot over a causal 256-frame window (dia2 pattern). Full-pipeline tflite-vs-eager audio corr 0.997 with identical EOS timing; per-graph corr 1.000000. See [pockettts/README.md](pockettts/README.md).

**Sample app**: [pockettts/](pockettts/) — voice picker (alba, marius, javert, charles, mary, eve), text → speech, AudioTrack playback, WAV export. Voice cloning needs the Mimi encoder, which only ships in Kyutai's gated repo (zeroed in the ungated weights) — preset voices only.

**Original project**: [kyutai-labs/pocket-tts](https://github.com/kyutai-labs/pocket-tts) | weights [CC-BY-4.0](https://huggingface.co/kyutai/pocket-tts), code MIT


### KittenTTS nano 0.8 (dynamic length)

KittenTTS nano (KittenML, 15M params, StyleTTS2 + ISTFTNet + mini-ALBERT, 8 voices, 24 kHz, Apache-2.0), the **first dynamic-sequence-length TTS in this zoo** — any sentence length runs on the same graphs, no padding buckets. Upstream is ONNX-only; this port **re-authors the model in TF/Keras from the ONNX weights** and converts with the official `TFLiteConverter`, whose **fused dynamic-length TFLite LSTM kernels** clear the wall that keeps torch-path TTS exports fixed-length (torch.export specializes the LSTM time axis; litert-torch additionally bakes trace lengths into RESHAPEs on any dynamic graph). CPU/XNNPACK target (Raspberry Pi class); Mac M-series RTF **0.017** (fp32 or fp16). Fidelity sits inside the reference's own stochastic noise floor: log-mel corr **0.984** vs the deterministic ONNX, where two runs of the stochastic ONNX itself agree only to 0.983. Streaming: sentence-level = exact; chunked vocoder = approximate (AdaIN whole-utterance statistics), log-mel 0.970.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Predictor | build via [kittentts/scripts](kittentts/) | 33.8 / 17.0 MB (fp32/fp16) | input_ids [1,N] int32 + style [1,256] + speed [1] | d [1,N,256] + t_en [1,N,128] + durations [N] int32 | Interpreter CPU |
| Prosody + harmonics | build via [kittentts/scripts](kittentts/) | 3.3 / 1.7 MB | en [1,T,256] + style | f0 [1,2T] + n [1,2T] + har [1,120T+1,22] | Interpreter CPU |
| Vocoder (ISTFTNet) | build via [kittentts/scripts](kittentts/) | 26.4 / 13.4 MB | asr [1,T,128] + f0 + n + har + style | wav [1,600T] @ 24 kHz | Interpreter CPU |

Host glue is ~10 lines of numpy (`repeat` expansion — bit-exact vs the ONNX in-graph `Loop`). Text frontend is espeak-ng IPA (GPL — run out-of-process, or reuse the kokoro DeepPhonemizer G2P). See [kittentts/README.md](kittentts/README.md).

**Original project**: [KittenML/KittenTTS](https://github.com/KittenML/KittenTTS) | [Apache-2.0](https://huggingface.co/KittenML/kitten-tts-nano-0.8-fp32)

### Inflect-Nano-v2 (dynamic length, exact streaming)

Inflect-Nano-v2 (4.0M params, VITS-family end-to-end TTS, English, fixed male voice, 24 kHz, Apache-2.0) — the **smallest TTS in the zoo (8.2 MB fp16)** and the one with **exact intra-sentence streaming**: the decoder is fully convolutional with no normalization layers, so overlap-discard chunking reproduces the full decode at corr **1.000000** (first chunk 25–32 ms on Mac). Converted by re-authoring the VITS inference graph in TF from the released torch checkpoint (2-graph split, both axes dynamic; use_sdp=false so duration prediction is deterministic convs). Decoder wav corr vs PyTorch: **1.000000** (maxerr 2.6e-5). Mac M-series RTF **0.020**.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Text encoder | build via [inflect/scripts](inflect/) | 3.5 / 1.8 MB (fp32/fp16) | tokens [1,N] int32 | m_p, logs_p [1,N,128] + logw [1,N,1] | Interpreter CPU |
| Decoder (flow + HiFi-GAN) | build via [inflect/scripts](inflect/) | 12.6 / 6.4 MB | z_p [1,T,128] | wav [1,256·T] @ 24 kHz | Interpreter CPU |

Host: `durations = ceil(exp(logw)/speed)`, `np.repeat` expansion, `z_p = m_p + randn·exp(logs_p)·variation`. See [inflect/README.md](inflect/README.md).

**Original project**: [owensong/Inflect-Nano-v2](https://huggingface.co/owensong/Inflect-Nano-v2) | [Apache-2.0](https://huggingface.co/owensong/Inflect-Nano-v2)

### tiny-voca

tiny-voca (n4ze3m, 4.5M params, English, two voices, 24 kHz, Apache-2.0) as three LiteRT `.tflite` files for the CPU. One call of each file, in the table's order, took 148.4, 64.7 and 40.0 ms on a Snapdragon Galaxy S26 (8 threads) and 464.2, 204.4 and 127.2 ms on a Pixel 11 Pro (1 thread), with LiteRT 2.3.0 through its C API on 2026-11-30. Creating the `CompiledModel` with the GPU accelerator failed for `tiny-voca_fp32.tflite` on both phones. The text-to-phoneme step (dizione, the publisher's English front end) is not in the files.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Whole model, up to 16.4 s per call | [tiny-voca_fp32.tflite](https://huggingface.co/litert-community/tiny-voca) | 23.4 MB | tokens + stress [1,256] int32, voice [1] int32 (0 = F2, 1 = M2), speed + pitch_shift + pitch_range [1] float32, noise [1,393216] float32 | audio [1,393216] @ 24 kHz, durations [1,256] int32, total_frames [1] int32 | CompiledModel CPU |
| Same weights, up to 9.6 s per call | [tiny-voca_fp32_128.tflite](https://huggingface.co/litert-community/tiny-voca) | 22.5 MB | as above, with tokens + stress [1,128] and noise [1,229376] | audio [1,229376] @ 24 kHz, durations [1,128], total_frames [1] | CompiledModel CPU |
| Same weights, up to 6.8 s per call | [tiny-voca_fp32_64.tflite](https://huggingface.co/litert-community/tiny-voca) | 22.2 MB | as above, with tokens + stress [1,64] and noise [1,163840] | audio [1,163840] @ 24 kHz, durations [1,64], total_frames [1] | CompiledModel CPU |

**Sample app**: [tiny-voca-speaker/](tiny-voca-speaker/) — type English text, choose the F2 or M2 voice, tap Speak, and save the speech as an alarm sound.

**Original project**: [n4ze3m/tiny-voca](https://huggingface.co/n4ze3m/tiny-voca) | Apache-2.0

# Vision-Language Model

### Sopro v2 turbo (zero-shot voice cloning)

Sopro v2 turbo (Samuel Vitorino, 121M core + 36M encoders/vocoder, Apache-2.0): **zero-shot voice cloning** for English, European Portuguese, French and German from a 10 s reference clip. Three neural stages follow the reference encoders: a 12-layer **semantic AR LM** (512-wide, QK-RMSNorm, RoPE, SwiGLU) samples FSQ speech tokens (1 token = 1024 samples); an 8-layer **flow-matching DiT** (AdaLN-Zero, 2 Euler steps on a sway grid) turns tokens + reference mel into a 100-band mel; a **Vocos** vocoder (causal ConvNeXt → log-magnitude/phase) feeds a host iSTFT. Spectral steps (three mel front-ends, iSTFT) stay on the host, as in Kokoro. **8 static graphs + a 3-graph streaming vocoder** (start 64→37, step 64→64, flush →27 frames; exact against the offline decode, max err 3.9e-4). On a Galaxy S26 (LiteRT 2.2.0, release build) the Android app streams with a 2.07 s median time-to-first-audio and RTF 0.41: acoustic DiT and both encoders on the GPU (encoders at FP32 precision), AR and vocoder on the CPU — see [sopro/README.md](sopro/README.md) for the placement table and its evidence; Pixel 8a pending. fp32: teacher-forced waveform corr ≥ 0.99999 vs PyTorch on 24 utterances, AR greedy replay 2920/2920, semantic tokens 235/235; free-running with the same sampler and seed reproduces the PyTorch token sequences 24/24. Ship set = every graph plain wfp16 + native-int8 AR: free-running WER **1.26 %** (Whisper turbo; PyTorch pipeline 1.11 %), speaker cosine **0.926** (PyTorch 0.926), HNR within 0.011 dB of the fp32 set, contended RTF 0.44 (fp32 set 0.34).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Ship set (8 graphs + streaming vocoder, wfp16) | [sopro-v2-turbo](https://huggingface.co/litert-community/sopro-v2-turbo) | ≈ 470 MB wfp16 (fp32 set 1.5 GB also shipped) | reference log-mels + text tokens; see `contract.json` | 24 kHz waveform (host iSTFT) | Galaxy S26: CompiledModel GPU (acoustic, encoders) + CPU (AR, vocoder); Pixel 8a pending |
| AR merged, native int8 | [sopro-v2-turbo](https://huggingface.co/litert-community/sopro-v2-turbo) | 55 MB | `prefill` / `step` signatures, packed KV [1,96,1024,64] on the host | logits [1,4377] + new k,v | CompiledModel CPU |

**Conversion** (litert-torch, exact re-authoring only — no activation approximations): runtime additive masks (key-only bias `[1,1,1,T]`) and a runtime `frame_to_token` gather index make one static graph exact for any valid length; packed-KV AR step with the cache on the host (dia2 / Pocket TTS pattern) and a **2-signature merged AR file sharing weights** (223 MB instead of 421); the causal vocoder is padded exactly by multiplying the residual by the frame mask **after the embed LayerNorm and every ConvNeXt block** (fp64 difference 1e-13); every parameter is cloned contiguous before export (litert-torch #1061 alias probe 0). **Reduced-precision gates by domain**: acoustic graphs in mel space — fp16 DiT weights become phase differences through the 2-step ODE (one utterance: raw corr 0.977, log-mel corr 0.9999, WER/speaker unchanged) — and vocoders in waveform space (a 0.6 rad tensor error on the phase channel at a near-silent bin leaves the waveform at corr 0.99994). The host mel mirror must use an **fp32 FFT**: NumPy's default `rfft` runs in fp64 and drifts 1e-3 in quiet bands against torch. Toolchain facts: PT2E export needs `convert_pt2e(..., fold_quantize=False)` as litert-torch documents — with `fold_quantize=True` the converter fails for every module rank (`stablehlo.uniform_dequantize`), so the earlier "rank-3 Conv1d wall" was a misreading; and the macOS ai-edge-litert 2.2.0 wheel's GPU-only `CompiledModel` SIGSEGVs at creation on a trivial graph while the 2.1.6 wheel runs it on Metal. See [sopro/README.md](sopro/README.md).

**Original project**: [samuel-vitorino/sopro](https://github.com/samuel-vitorino/sopro) | [Apache-2.0](https://huggingface.co/samuel-vitorino/sopro-v2-turbo)

### SmolVLM-256M

SmolVLM: On-device vision-language model that can describe images and answer questions about them. SigLIP vision encoder compresses images to just 64 visual tokens via pixel shuffle, feeding into a SmolLM2 language model for text generation with streaming output.

Vision encoder converted via **litert-torch** with SigLIP position embedding pre-computation (bypassing torch.bucketize). LM decoder exported to ONNX with causal mask patch. Repetition penalty prevents generation loops.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Vision Encoder | [smolvlm_vision.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/smolvlm_vision.tflite) | 357 MB | Float32 [1, 3, 512, 512] NCHW | Float32 [1, 64, 576] | CompiledModel GPU |
| LM Decoder | [smolvlm_decoder.onnx](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/smolvlm_decoder.onnx) | 515 MB | Float32 [1, seq, 576] | Float32 [1, seq, 49280] | ONNX Runtime CPU |
| Token Embeddings | [embed_tokens.bin](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/embed_tokens.bin) | 108 MB | — | Float32 [49280, 576] | — |

**Preprocessing**: Image normalized to [-1, 1] (pixel/127.5 - 1). Center-crop to square, resize to 512x512. NCHW layout.

**Generation**: Greedy decoding with repetition penalty 1.2x. Prompt format: `<|im_start|>User:<image>{prompt}<end_of_utterance>\nAssistant:`

**Sample app**: [smolvlm/](smolvlm/) — Image picker + text prompt + streaming response.

**Original project**: [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | [Apache-2.0](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)

### SmolVLA (lerobot/smolvla_base)

SmolVLA: vision-language-action robot policy from Hugging Face lerobot. One camera image, a task string and the robot state go in; a chunk of 50 future actions comes out. It runs as three fixed-shape graphs plus a host loop: the SigLIP vision encoder, the 16 SmolVLM2 layers that fill a K/V cache, and one flow-matching expert step that the loop calls 10 times.

Converted via **litert-torch** from re-authored modules (exact rewrites only). The RMSNorm/LayerNorm of the vision and prefix graphs use exact down-scaled forms, because the stock formulas overflow at the GPU's default fp16 precision (the prefix residual stream reaches about 2,570). On a Galaxy S26 (SM8850, LiteRT 2.2.0) every node of the three graphs delegates to `LITERT_CL`. One action chunk takes 207 ms at the default GPU precision (actions within 3.4e-2 of lerobot float32 on the fixture input) or 352 ms with FP32 precision (within 1.4e-3), with 2.4 / 3.8 GB process PSS.

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Vision encoder | built by `smolvla/scripts/build_smolvla.py` | 195 MB (fp16 weights) | image [1, 3, 512, 512], pos_embed [1, 1024, 768] | img_emb [1, 64, 960] | CompiledModel GPU |
| VLM prefix (16 layers) | same | 297 MB | img_emb, lang_emb [1, 48, 960], state [1, 32], attn_bias [1, 1, 113, 113], rope cos/sin [1, 1, 113, 32] | k_all, v_all [1, 80, 113, 64] | CompiledModel GPU |
| Expert step (x10 per chunk) | same | 200 MB | x_t [1, 50, 32], time_emb [1, 1, 720], k_all, v_all, 2 masks, 4 RoPE tables | v_t [1, 50, 32] | CompiledModel GPU |

**Host side** (Python reference, `smolvla/scripts/smolvla_host.py`): letterbox to 512x512 with zero padding on the left and top, then x*2-1; SmolVLM2 tokenizer (48 tokens); fp16 embedding-table lookup; attention masks, RoPE and time tables; 10 Euler steps (dt = -0.1).

**Scripts**: [smolvla/](smolvla/) — build, verification against lerobot, the host loop and the Galaxy S26 results.

**Original project**: [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base) | Apache-2.0

# Text Generation

### RWKV-7 World 0.1B

The first **autoregressive language model running its full forward pass on the LiteRT `CompiledModel` GPU delegate** (RNN mode, host-side state). [RWKV-7](https://github.com/BlinkDL/RWKV-LM) is an RNN: one token per step with a fixed-size recurrent state, so the whole model fits a single static GPU graph — no KV cache growth, no dynamic shapes, no CPU fallback for any op. (The earlier Qwen3 embedding/reranker ships were encoders; this is generation.)

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| RWKV-7 World 0.1B (step) | [rwkv7_step_fp16.tflite](https://huggingface.co/litert-community/RWKV-7-World-0.1B-LiteRT) | 282 MB | Float32 `x_emb[1,768]`, `att_shift[12,768]`, `ffn_shift[12,768]`, `wkv[144,64,64]` | Float32 `logits[1,65536]` + 3 updated states | [BlinkDL/rwkv-7-world](https://huggingface.co/BlinkDL/rwkv-7-world) | [Apache-2.0](https://huggingface.co/BlinkDL/rwkv-7-world) | [rwkv7/](rwkv7/) |

**Host side**: token embedding row lookup from a memory-mapped fp16 table (~100 MB, GATHER is GPU-banned), greedy argmax over the 65536 logits, and recycling the three recurrent states into the next step. Prefill = the same step loop over the prompt. Tokenizer: RWKV World greedy longest-match trie (Kotlin port, fixture-tested against the Python reference).

**Conversion** (`rwkv7/scripts/build_rwkv7_step.py`, litert-torch): wkv7 recurrence at T=1 re-authored as plain 4D BMM/elementwise; `GroupNorm(heads)` → manual per-head mean/var; `F.normalize` → `x·rsqrt(Σx²+eps)`; `softplus` → branch-free `relu(z)+log1p(exp(-|z|))` (stock lowering emits GREATER+SELECT); export inputs `.clone()`d. Result: **1863/1863 nodes on the delegate, 1 partition**, ~18 ms/token (fp16, Pixel 8a). Step-vs-GPT-mode parity corr 1.0000000; device 30-token greedy generation tracks desktop fp32 (28/30 identical, 2 near-tie rank-2 picks, prefill corr 0.99995).

**Sample app**: [rwkv7/](rwkv7/) — prompt/chat UI with streaming tokens, greedy decoding, tok/s stats.

# Voice Assistant

### Whisper + SmolLM2 + Kokoro pipeline

Full on-device conversational pipeline running entirely offline on a Pixel-class device. Hands-free with **Silero VAD** driving turn taking and barge-in:

```
mic ─► AudioRecord (VOICE_COMMUNICATION + AEC/NS/AGC)
     ─► Silero VAD v5 (ONNX CPU, 32 ms chunks) ─► SegmentTracker hysteresis
     ─► [SPEECH_END] Whisper-tiny STT (TFLite GPU + ONNX CPU decoder)
     ─► SmolLM2-135M chat (ONNX CPU, cancellable streaming)
     ─► EnglishPhonemizer (CMU dict + ARPABET → IPA)
     ─► Kokoro-82M TTS (ONNX, NNAPI EP)
     ─► AudioTrack streaming playback (hard-stoppable on barge-in)
```

**Hands-free turn taking.** Tap **Listen** once. The mic stays open, VAD watches every 32 ms chunk, and a 600 ms trailing silence after a speech segment automatically submits the captured audio to the pipeline. A 5-chunk preroll ring buffer is prepended to the capture so the first phoneme that triggered VAD is not clipped.

**Barge-in.** While the assistant is replying, mic + VAD keep running. A new SPEECH_START event during THINKING/SPEAKING flips the in-flight turn's cancellation flag, hard-stops the AudioTrack, aborts the LM generation between tokens, and starts capturing the new utterance as the next turn.

**Streaming TTS** drops time-to-first-audio from ~4.5 s to **~1.5 s** on Pixel 8a: the LM token-by-token callback detects sentence boundaries, each completed sentence is phonemized and synthesized while the LM keeps generating, and audio chunks are pushed to a player thread via a blocking queue. Each chunk plays via a one-shot MODE_STATIC AudioTrack, decoupling the LM/TTS producer from playback duration.

**Per-stage on Pixel 8a** (short replies):
- STT: ~700 ms
- LM: ~1000-1500 ms
- TTS total: ~1100 ms (sentence-chunked)
- End-to-end: ~5 s for a typical Q&A turn

| Component | Model | Size |
| --------- | ----- | ---- |
| VAD | [silero_vad.onnx](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/silero_vad.onnx) | 2.3 MB |
| STT encoder | [whisper_encoder.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/whisper_encoder.tflite) | 33 MB |
| STT decoder | [whisper_decoder.onnx](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/whisper_decoder.onnx) | 199 MB |
| LM decoder | [smolvlm_decoder.onnx](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/smolvlm_decoder.onnx) | 515 MB |
| LM embeddings | [embed_tokens.bin](https://github.com/john-rocky/LiteRT-Models/releases/download/v2/embed_tokens.bin) | 108 MB |
| TTS | [model_fp16.onnx](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/onnx/model_fp16.onnx) | 163 MB |
| TTS voices | [voices/*.bin](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/tree/main/voices) | 510 KB each |

**Sample app**: [voiceassistant/](voiceassistant/) — Listen toggle, idle/listening/capturing/thinking/replying state indicator, transcript + streaming response display, hands-free turn taking, barge-in. English-only for the MVP.

# Audio Codec

### DAC 16kHz

[Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) (DAC, 16 kHz) — a neural audio codec on **CompiledModel GPU**. Compresses 1 s of audio to 12×50 = 600 int codes (~43:1) and reconstructs it; the convolutional encoder/decoder run on the GPU, the RVQ on CPU (~1 ms). The sample app round-trips a clip and plays original vs. reconstructed to A/B by ear.

**On-device (Pixel 8a, Tensor G3 — verified):** encoder **367/367** + decoder **398/398** nodes on the LiteRT GPU delegate (`LITERT_CL`, no CPU fallback), warm **RTF ≈ 0.82** (faster than real-time), reconstruction **corr 1.0** vs PyTorch DAC.

| Model | Download | Size | Input → Output | Original Project | License | Sample App |
| ----- | -------- | ---- | -------------- | ---------------- | ------- | ---------- |
| Encoder | [HF: mlboydaisuke/DAC-16kHz-LiteRT](https://huggingface.co/mlboydaisuke/DAC-16kHz-LiteRT) | 43 MB FP16 | audio [1,1,16000] → latent [1,1024,50] | [descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec) | MIT | [dac/](dac/) |
| Decoder | (same HF repo) | 105 MB FP16 | latent [1,1024,50] → audio | — | MIT | [dac/](dac/) |

**Pipeline**: audio → encoder.tflite (GPU) → RVQ encode (CPU) → codes[12,50] → RVQ decode (CPU) → decoder.tflite (GPU) → audio.

**GPU compatibility**: the decoder's `ConvTranspose1d` are rewritten to a GPU-clean **zero-stuff** form (`ZeroStuffConvT1d` — the real DAC's odd stride-5 transposed conv fails converter legalization and `TRANSPOSE_CONV` is rejected by Mali); the RVQ (`EMBEDDING_LOOKUP` + int64 indices, Mali-rejected) runs on CPU. The big tflites are pushed to the app's filesDir via `dac/scripts/install_to_device.sh`.

### Mimi (Kyutai 2024)

[Mimi](https://huggingface.co/kyutai/mimi) (Kyutai/Moshi streaming neural codec, 24 kHz, 12.5 Hz) — a **hybrid** on-device codec: the heavy SEANet convolutional halves run on **CompiledModel GPU**, the two 8-layer Transformers + split RVQ on CPU. A 2 s clip round-trips faster than real-time; the app A/Bs original vs. reconstructed.

**On-device (Pixel 8a, Tensor G3 — verified):** enc_conv **189/189** + deconly **220/220** nodes on the LiteRT GPU delegate (`LITERT_CL`); encoder/decoder Transformers on CPU (XNNPACK). encode ≈ 0.49 s · decode ≈ 0.18 s for 2 s → **RTF ≈ 0.35**; reconstruction at the codec's own quality floor (device-vs-input corr = the PyTorch Mimi reference).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| enc_conv | [HF: litert-community/Mimi](https://huggingface.co/litert-community/Mimi) | 24 MB FP16 | audio [1,1,L] → feat [1,512,Se] | CompiledModel GPU |
| enc_tx | (same) | 50 MB FP16 | feat [1,Se,512] → emb [1,512,Tc] | CompiledModel CPU |
| dec_tx | (same) | 48 MB FP16 | emb [1,512,Tc] → conv_in [1,512,seq] | CompiledModel CPU |
| deconly | (same) | 28 MB FP16 | conv_in [1,512,seq] → audio [1,1,L] | CompiledModel GPU |
| RVQ weights | `mimi_rvq.bin` | 69 MB | codes ↔ emb (32 codebooks) | CPU |

**Why hybrid (the C33 result)**: every op is GPU-clean and the convs are fp16-exact on Mali (decoder-only fed the exact transformer output = **48 dB**), but the decoder transformer's residual stream reaches **|x|=27** and the Mali fp16 compute loses precision there (full-GPU decode ~12 dB on real speech). It behaves **identically standalone and fused** on device, so this is fp16 **precision**, not a fusion collapse — **the Matcha "C33" transformer-fusion bug does NOT generalize** to Mimi's own transformer (it is diffusers-specific). Transformers → CPU (tiny, exact); convs → GPU. RVQ → CPU (Euclidean argmin + int64, Mali-rejected).

**Re-authoring** (litert-torch): GELU→tanh-GELU, RoPE→baked cos/sin + rotate_half, causal mask→baked additive bias, `MimiLayerScale`→bake into Linear, depthwise `ConvTranspose1d`→grouped `ZeroStuffConvT1d`, `MimiConv1d` causal pad→baked `F.pad`, `nn.ELU`→`relu(x)−relu(1−exp(min(x,0)))`, replicate-pad→SLICE+CONCAT. Per-graph tflite-vs-torch corr 1.0; full round-trip corr 1.0. See [mimi/scripts/](mimi/scripts/) and [GPU Compatibility Notes](#gpu-compatibility-notes).

**Sample app**: [mimi/](mimi/) — round-trips a clip, plays original vs. reconstructed (AudioTrack).

**Original project**: [kyutai/mimi](https://huggingface.co/kyutai/mimi) | [CC-BY-4.0](https://huggingface.co/kyutai/mimi)

# Audio Classification

### wav2vec2 Keyword Spotting

[wav2vec2](https://huggingface.co/facebook/wav2vec2-base) keyword spotting ([`superb/wav2vec2-base-superb-ks`](https://huggingface.co/superb/wav2vec2-base-superb-ks)) running **fully on CompiledModel GPU**. Classifies 1 s of 16 kHz audio into 12 Speech-Commands labels. **No FFT anywhere** — the raw waveform goes straight into a 1D-conv feature extractor (no mel step), so the whole model rides the GPU delegate. The sample classifies a bundled clip and records keywords from the mic.

**On-device (Pixel 8a, Tensor G3 — verified):** frontend **134/134** + head **893/893** nodes on the LiteRT GPU delegate (`LITERT_CL`), end-to-end ~19 ms for a 1 s clip (**RTF ≈ 0.02**); real-speech validation 10/10 keywords, device-vs-CPU logits corr 0.9995.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| frontend | [HF: litert-community/wav2vec2-keyword-spotting](https://huggingface.co/litert-community/wav2vec2-keyword-spotting) | 9 MB FP16 | audio [1,16000] → feat [1,49,768] | CompiledModel GPU |
| head | (same repo) | 181 MB FP16 | feat [1,49,768] → logits [1,12] | CompiledModel GPU |

**Why two graphs**: the model is op-clean but the full 1008-node graph exceeds the Mali shader-compile limit (fails fused); splitting at the conv-frontend / transformer-encoder boundary makes each half compile (134/134 + 893/893). Both run on the GPU.

**Re-authoring** (litert-torch): GELU→tanh-GELU, feature-extractor GroupNorm→GN4D, pos-conv `weight_norm` fold, `create_bidirectional_mask`→None, and the `use_weighted_layer_sum` head accumulated incrementally with **baked** softmax layer-weights (stack-13 + runtime `w[i]` gathers split the Mali partition). Residual peaks at `|x|≈3.2` so it is fp16-exact on GPU (no CPU fallback). Per-graph tflite-vs-torch corr 1.0. See [wav2vec2-kws/scripts/](wav2vec2-kws/scripts/).

**Sample app**: [wav2vec2-kws/](wav2vec2-kws/) — bundled-clip classify on launch + mic Record button.

**Original project**: [superb/wav2vec2-base-superb-ks](https://huggingface.co/superb/wav2vec2-base-superb-ks) | [Apache-2.0](https://huggingface.co/facebook/wav2vec2-base)

### PANNs CNN14 Audio Tagging

[PANNs](https://github.com/qiuqiangkong/audioset_tagging_cnn) **CNN14** (`Cnn14_mAP=0.431`) general sound-event tagging — predicts probabilities over the **527 AudioSet classes** (speech, music, instruments, animals, vehicles, alarms, household sounds…) for ~10 s of audio. Multi-label, so several tags can be high at once. The CNN body runs **fully on CompiledModel GPU**; only the log-mel front-end is host-side (it overflows fp16). Distinct from wav2vec2 keyword-spotting (fixed speech commands) — this is open-domain environmental sound tagging.

```
waveform[320000] --[Kotlin log-mel]--> logmel[1,1,1001,64] --[GPU CNN14]--> probs[527] (sigmoid)
```

**On-device (Pixel 8a, Tensor G3 — verified):** CNN body **45/45** nodes on the LiteRT GPU delegate (`LITERT_CL`), **1 partition** (single graph, no CPU fallback); ~124 ms GPU + ~99 ms host log-mel ≈ **0.22 s** per 10 s clip; bundled-clip self-test → top tag "Speech" (matches PyTorch).

| Stage | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| log-mel | (Kotlin `MelSpectrogram.kt`) | — | waveform [320000] → logmel [1,1,1001,64] | CPU |
| CNN14 | [HF: litert-community/PANNs-CNN14-AudioSet-LiteRT](https://huggingface.co/litert-community) | 162 MB FP16 | logmel [1,1,1001,64] → probs [1,527] | CompiledModel GPU |

**Why the log-mel is host-side**: PANNs' spectrogram is a torchlibrosa *DFT-as-Conv1d*, so there is **no FFT op** and the raw-audio graph is almost GPU-clean — the only blocker is the STFT centering reflect-pad (one `GATHER_ND`, removable with `pad_mode='constant'`, corr 1.0). But litert-torch merges the STFT's cos and sin conv weights into one ([litert-torch #1061](https://github.com/google-ai-edge/litert-torch/issues/1061): two non-contiguous constants of one shape alias each other, so the graph carries a single conv and the fp32 spectrogram sits at corr 0.7–0.8 against PyTorch), and `|STFT|²` (~1e6) overflows fp16 on Mali → NaN. So the spectral front-end runs on the CPU in Kotlin (Whisper/Kokoro pattern), matched to torchlibrosa exactly (host log-mel vs torch corr 1.000000, max\|d\| 0.0017). The CNN body (`bn0` + 6 conv blocks + pooling + 2 FC + sigmoid) is a pure CNN and converts at **corr 1.000000 in fp32 and fp16** (op-check banned NONE, >4D 0). Mel basis exported to `assets/mel_basis.bin` [64,513]; periodic Hann + radix-2 FFT in Kotlin. See [panns/scripts/](panns/scripts/).

**Sample app**: [panns/](panns/) — bundled-clip self-test on launch + **Record 10 s & tag** button with a top-tags bar chart.

**Original project**: [qiuqiangkong/audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) | code [MIT](https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/LICENSE.MIT), weights [CC-BY-4.0](https://zenodo.org/record/3987831)

# Pitch Detection

### CREPE

[CREPE](https://github.com/marl/crepe) monophonic pitch (f0) estimation running **fully on CompiledModel GPU**. A 1024-sample (16 kHz) window → activations over **360 pitch bins** (20 cents each); the host decodes to a frequency + nearest note. The sample is a **real-time tuner** — it listens to the mic and shows the live note and how many cents flat/sharp you are.

```
frame[1,1024] (16 kHz, per-frame zero-mean/unit-var) --[GPU CNN]--> activations[1,360] --[host]--> Hz → note
```

**On-device (Pixel 8a, Tensor G3 — verified):** CNN **49/49** nodes on the LiteRT GPU delegate (`LITERT_CL`), **1 partition** (single graph, no CPU fallback); ~75 ms/frame (full model); self-test (synthesized 440 Hz) → **A4, 440.4 Hz**.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| CREPE (full) | [HF: litert-community/CREPE-pitch-LiteRT](https://huggingface.co/litert-community) | 44.5 MB FP16 | frame [1,1024] → activations [1,360] | CompiledModel GPU |

**GPU compatibility**: the whole network is a **pure CNN** — 6× {zero-pad → Conv2d → ReLU → BatchNorm → MaxPool} + permute/reshape (≤4D) + Linear + sigmoid. No banned ops; per-frame normalization keeps activations ~O(1) so there is no fp16-on-Mali precision issue (banned NONE, >4D 0, fp16 tflite-vs-torch corr **1.000000**). The 44.5 MB model is bundled in assets. Decode: `cents = 20·bin + 1997.379…`, `Hz = 10·2^(cents/1200)`, activation-weighted around the peak; nearest note from `midi = 69 + 12·log2(Hz/440)`. See [crepe/scripts/](crepe/scripts/).

**Sample app**: [crepe/](crepe/) — 440 Hz self-test on launch + live mic tuner (note + cents gauge, `AudioSource.UNPROCESSED`).

**Original project**: [marl/crepe](https://github.com/marl/crepe) (ICASSP 2018) | [MIT](https://github.com/marl/crepe/blob/master/LICENSE); PyTorch weights via [torchcrepe](https://github.com/maxrmorrison/torchcrepe) (MIT)

# Audio Source Separation

### TIGER-DnR (Dialog / Effects / Music)

[TIGER](https://github.com/JusperLee/TIGER) (ICASSP 2025) **cinematic sound separation** running **fully on
CompiledModel GPU**: split any clip (movie scene, game, vlog) into **Dialogue / Sound effects / Music** stems
on the phone. Three sibling ~1.4 M-param band-split TIGER graphs (dialog / effect / music, trained on the
openly-built [DnR](https://github.com/darius522/dnr-utils) dataset) each process a 12.06 s 44.1 kHz chunk; per
DnR convention each graph contributes one stem. The **STFT runs inside the GPU graph** (windowed DFT as one
`Conv1d`); the host does only reflect-pad, iSTFT and overlap-add.

```
wav[1,534016] --[GPU: DFT-conv STFT → 57-band split → 8 weight-tied freq/frame UConv+MHSA iters → complex masks]--> (real, imag)[1,3,1025,1040] --[host iSTFT+OLA]--> stems
```

**On-device (Pixel 8a, Tensor G3 — verified):** **23 974 / 23 974** nodes on the LiteRT GPU delegate
(`LITERT_CL`), **1 partition** — the largest single graph in this zoo (10× NAFNet) — device-vs-PyTorch waveform
corr **0.99987**; ~4.5 s per 12.06 s chunk per stem-graph.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| TIGER-DnR (dialog/effect/music) | [HF: litert-community/TIGER-DnR-LiteRT](https://huggingface.co/litert-community) | 16.1 MB FP16 × 3 | wav [1,534016] → spec real+imag [1,3,1025,1040] | CompiledModel GPU |

**GPU compatibility**: no RNN / gather / dense warp, but heavy exact re-authoring: folded-batch `Conv1d` →
4D `(1,k)`-`Conv2d`; per-sample `GlobLN` → per-position chained-mean SafeNorm; chunk length chosen so T=1040
is divisible by 16 → every adaptive pool is a uniform `AVERAGE_POOL_2D` and every nearest resize an exact
integer-repeat (on-stride `RESIZE_NEAREST`); non-uniform band axis via constant one-hot/averaging
`FULLY_CONNECTED`; MHSA → per-head batch-1 3D BMM (1/√d folded into Q); PReLU → `relu(x) − w·relu(−x)`;
6-D mask view → static channel slices. Two device-only Mali fixes: **norm eps 1e-8/1e-5 underflows to 0 in
fp16** (silent bands → 0/0 = NaN that spreads across time; eps=1e-4 is exact-equivalent) and the mask head's
**dim-1 broadcast MUL** (`[1,1,bw,T] × [1,3,bw,T]`) mis-executes (all stems became source 0; rewritten as
per-source same-shape arithmetic). banned NONE, >4D 0, fp16 tflite-vs-torch corr 0.99991.

**Sample app**: [tiger/](tiger/) — pick an audio/video clip (or record 15 s) → separate → play each stem.

**Original project**: [JusperLee/TIGER](https://github.com/JusperLee/TIGER) (MIT) | weights
[JusperLee/TIGER-DnR](https://huggingface.co/JusperLee/TIGER-DnR) (Apache-2.0)

# Speaker Diarization

### pyannote 3.1 stack (segmentation + WeSpeaker)

On-device **"who spoke when"**: record a conversation (or pick a clip) → per-speaker timeline +
per-speaker playback. The [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
recipe (MIT) ported to Android — the single biggest-demand audio pipeline on HF (~8M downloads/month)
with no Android/LiteRT port until now.

```
pcm 16 kHz → [10 s windows]—[PyanNet powerset seg, ONNX CPU]→ local speakers
           → solo audio per (window, speaker) —[kaldi fbank+CMN, Kotlin]→ [1,500,80]
           —[WeSpeaker ResNet34, GPU]→ 256-d embeddings —[AHC clustering, host]→ timeline
```

**On-device (Pixel 8a, Tensor G3 — verified):** embedding **108/108** nodes `LITERT_CL`
(1 partition), **~1.2 ms**/window, device-vs-PyTorch cosine **0.99997**; segmentation ONNX
corr 1.0 / argmax agreement 100% vs PyTorch. End-to-end mirror of the app pipeline separates a
male/female test conversation correctly (2 speakers, correct turns).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| WeSpeaker ResNet34 embedding | [HF: litert-community/Speaker-Diarization-LiteRT](https://huggingface.co/litert-community) | 13.4 MB FP16 | fbank [1,500,80] → embedding [1,256] | CompiledModel GPU |
| pyannote segmentation-3.0 | same repo | 5.9 MB ONNX | wav [1,1,160000] → powerset [1,589,7] | onnxruntime CPU |

**GPU compatibility**: the WeSpeaker ResNet34 is a pure CNN with no maxpool stem (stride-2 convs) —
converts with **zero re-authoring** except the StatsPool std (down-scaled unbiased variance,
fp16-safe). The segmentation BiLSTM has no Mali GPU kernel → onnxruntime CPU (tiny model, the
Silero-VAD pattern). The kaldi-fbank front-end (hamming 25/10 ms, 80 mel, ×2¹⁵, CMN) is ported to
Kotlin with precomputed mel banks, verified against `torchaudio.compliance.kaldi.fbank` (corr 1.0).

**Sample app**: [diarization/](diarization/) — record up to 120 s or pick a clip → colored
per-speaker timeline, talk-time summary, per-speaker playback.

**Original projects**: [pyannote/pyannote-audio](https://github.com/pyannote/pyannote-audio) (MIT) |
[segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) (MIT) |
[WeSpeaker](https://github.com/wenet-e2e/wespeaker) weights
[pyannote/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM) (CC-BY-4.0)

### Nemotron-3-Diarization (streaming Sortformer, 8 speakers)

NVIDIA's Nemotron-3-Diarization (100M, up to 8 speakers, OpenMDW-1.1): **streaming "who spoke when"**, one decision
per 10 ms frame, the first after 1.04 s of audio and then one step per 0.72 s. The 31-layer encoder and the output
head run **fully on the LiteRT CompiledModel GPU** on a Galaxy S26 (2,915 / 2,915 nodes on LITERT_CL, 1 partition);
the speaker cache and FIFO (the streaming state) are Kotlin host code. With graph B at GPU precision FP32 the device
closed loop matches transformers on the 97.6 s example clip: 100 % speaker-activity agreement, 37 / 37 segments
identical, every cache compression identical; 170.7 ms per step at audio-rate input (RTF 0.238). The whole-file
offline graph does the same clip in 1.0 s.

Converted via **litert-torch** from a plain-PyTorch re-authoring (checkpoint loaded unchanged): fixed-T packing of
`[speaker cache | FIFO | chunk + look-ahead]` with an additive attention bias and an in-graph row mask before the head
convolution, rotary tables as inputs, native GELU, rank-4 attention. Key fix: the LayerNorm inputs reach |x| ≈ 956,
so a plain LayerNorm overflows fp16 and returns wrong values without NaN (max |Δlogit| 38.2); all 64 LayerNorms use
SafeLayerNorm v2 **with eps divided by S²** (the unscaled eps shifted the FP32 logits by 3.0e-3).

| Model | Download Link | Size | Input | Output | API |
| ----- | ------------- | ---- | ----- | ------ | --- |
| Frontend (graph A) | [nemotron3_diar_frontend.tflite](https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT) | 2.1 MB | mel [1, 104, 128] | chunk_embeds [1, 13, 512] | CompiledModel GPU, FP32 |
| Encoder, streaming (graph B) | [nemotron3_diar_encoder_low_latency_fp16.tflite](https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT) | 198.7 MB | packed_embeds [1, 541, 512] + attn_bias [1, 1, 1, 541] + rope_cos / rope_sin [1, 1, 541, 64] | logits [1, 4328, 8] | CompiledModel GPU |
| Encoder, offline (graph B) | [nemotron3_diar_encoder_offline_fp16.tflite](https://huggingface.co/litert-community/Nemotron-3-Diarization-LiteRT) | 198.7 MB | the same, T = 684 | logits [1, 5472, 8] | CompiledModel GPU |

**GPU precision (graph B)**: FP32 170.7 ms per step, identical to the reference; FP16 (the GPU default) 115.1 ms,
but its small per-step differences change which frames the speaker cache keeps (37 → 40 segments, 21 flips); FP16
with FP32 accumulation 140.3 ms (2 flips). Graph A always runs FP32 (its rows stay in the cache).

**Preprocessing**: 16 kHz mono → log-mel in Kotlin (pre-emphasis 0.97, 400-sample Hann in a 512-point FFT, hop 160,
128 slaney mel bins, log(x + 2⁻²⁴), no normalization). The FFT is a port of pocketfft's real FFT so that quiet bins
round like torch.stft (a radix-2 FP32 FFT was 2.7e-4 off in the log domain).

**Post-processing**: sigmoid → mean of 8 rows per 80 ms frame → speaker cache / FIFO update with compression
(score, boost, top-k, silence slots), ported from transformers' `Nemotron3DiarizationSpeakerCache`; sigmoid > 0.5 per
speaker per 10 ms frame gives the timeline.

**Sample app**: [nemotron3diar/](nemotron3diar/) — Record or Pick clip → per-speaker timeline growing every 0.72 s,
graph B precision switch, per-step ms and RTF.

**Original project**: [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | [OpenMDW-1.1](https://openmdw.ai/license/1-1/)

# Speech Enhancement

### CMGAN (noise suppression)

[CMGAN](https://github.com/ruizhecao96/CMGAN) (TASLP 2024) **speech enhancement** running **fully on
CompiledModel GPU**: record in a noisy place (or pick a clip) and A/B the denoised result. One
1.83 M-param dual-path conformer per 2 s 16 kHz chunk; the **STFT and mag^0.3 power compression run
inside the GPU graph** — the host does only reflect-pad, un-compress, iSTFT, overlap-add.

```
wav[1,32400] --[GPU: DFT-conv STFT → mag^0.3 → dense encoder → 4×(time+freq conformer) → mask+complex decoders]--> (real, imag)[1,1,321,201] --[host: mag^(1/0.3) + iSTFT + OLA]--> denoised
```

**On-device (Pixel 8a, Tensor G3 — verified):** **1 651 / 1 651** nodes on the LiteRT GPU delegate
(`LITERT_CL`), **1 partition**; **~20 ms per 2 s chunk** (RTF ≈ 0.01); SI-SNR **+7.2 dB** on a
6.6 dB noisy sample (PyTorch +9.6 dB), device-vs-torch wav corr 0.997.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| CMGAN (VoiceBank-DEMAND) | [HF: litert-community/CMGAN-LiteRT](https://huggingface.co/litert-community) | 4.2 MB FP16 | wav [1,32400] → spec real+imag [1,1,321,201] | CompiledModel GPU |

**GPU compatibility**: the phase path **cancels algebraically** (`mask·mag·cos∠x ≡ mask·x_r` — no
atan2/cos/sin in-graph); Shaw relative positional embedding (Embedding-lookup GATHER) baked to a
constant + applied via a 2D `FULLY_CONNECTED` and the pad/reshape **skew** realignment; conformer
folded batches → batch-1 4D with channel-LN / 1×1-conv Linears / `(1,k)` depthwise; `mag^0.3` →
`exp(0.3·ln(·))` (POW banned); SPConvTranspose 5-D view → exact 4D reshape chain; InstanceNorm →
Safe spatial norm, BatchNorm (eval) → constant scale/shift, all eps ≥ 1e-4 (fp16 min-normal), no
dim-1 broadcasts. fp16 tflite-vs-torch corr 0.999999.

**Sample app**: [cmgan/](cmgan/) — record noisy audio (unprocessed mic) or pick a clip → A/B
Noisy vs Enhanced playback.

**Original project**: [ruizhecao96/CMGAN](https://github.com/ruizhecao96/CMGAN) (MIT), trained on
VoiceBank-DEMAND

### RE-USE (universal speech restoration)

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| RE-USE (NVIDIA NemotronLabs) | [HF: litert-community/NVIDIA-NemotronLabs-RE-USE-LiteRT](https://huggingface.co/litert-community/NVIDIA-NemotronLabs-RE-USE-LiteRT) | 54.2 MB (main), 44.3 MB (fastload), 2 s chunk, FP32 | log1p\|X\| + angle [1, 2, 401, 321] → magnitude + phase [1, 3, 401, 321] | CompiledModel GPU ([reuse/](reuse/)) |
| RE-USE-laughter (NVIDIA NemotronLabs) | [HF: litert-community/NVIDIA-NemotronLabs-RE-USE-laughter-LiteRT](https://huggingface.co/litert-community/NVIDIA-NemotronLabs-RE-USE-laughter-LiteRT) | 54.2 MB (main), 44.3 MB (fastload), 2 s chunk, FP32 | log1p\|X\| + angle [1, 2, 401, 321] → magnitude + phase [1, 3, 401, 321] | same graph layout and signature as RE-USE: the [reuse/](reuse/) app with the asset name changed (not yet run on a phone with these files) |

# Music Transcription

### Basic Pitch (audio-to-MIDI)

[Basic Pitch](https://github.com/spotify/basic-pitch) (Spotify, ICASSP 2022) **music transcription**
running **fully on CompiledModel GPU — including the conv-based CQT front-end**: play an instrument
(or sing) and see the notes on a piano roll. Re-authored from the official ONNX (bit-exact torch
reimplementation, corr 1.000000), 0.84 MB fp32.

**On-device (Pixel 8a, Tensor G3 — verified):** **241/241** nodes `LITERT_CL` (1 partition),
**~4.4 ms** per 2 s window; note-event F1@0.5 **0.98** vs reference, per-frame argmax agreement 98%.
Two device-only fp16 fixes: post-log clamp (recovers log(0)=-inf from the fp16-flushed 1e-10 floor,
desktop no-op) and per-bin CQT norm folded into per-octave kernel copies (exact; device contour
0.845 → 0.982).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Basic Pitch nmp | [HF: litert-community/Basic-Pitch-LiteRT](https://huggingface.co/litert-community) | 0.84 MB FP32 | wav [1,43844] → contour/note/onset posteriorgrams | CompiledModel GPU |

**Sample app**: [basicpitch/](basicpitch/) — record or pick a clip → piano roll + note events.

**Original project**: [spotify/basic-pitch](https://github.com/spotify/basic-pitch) (Apache-2.0)

# Image Matching

### XFeat (local features)

[XFeat](https://github.com/verlab/accelerated_features) (CVPR 2024) **local feature extraction +
matching** running **fully on CompiledModel GPU**: pick two photos of the same scene and see the
matched keypoints — the building block for AR, panorama stitching, SLAM and registration.

**On-device (Pixel 8a, Tensor G3 — verified):** **72/72** nodes `LITERT_CL` (1 partition),
**~0.4 ms** per 640×480 image, device-vs-PyTorch corr **0.9999**, fp16 **1.4 MB**. Host does
instance-norm, keypoint decode (8×8-cell logits + dustbin), NMS, bilinear descriptor sampling and
mutual-nearest-neighbor matching. Re-authoring: InstanceNorm host-side (fp16 spatial-reduction
overflow) and `_unfold2d` space-to-depth → an exact one-hot `Conv2d(1,64,k=8,s=8)`.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| XFeat | [HF: litert-community/xfeat-litert](https://huggingface.co/litert-community) | 1.4 MB FP16 | gray [1,1,480,640] → feats/keypoints/heatmap | CompiledModel GPU |

**Sample app**: [xfeat/](xfeat/) — pick two photos → side-by-side match lines.

**Original project**: [verlab/accelerated_features](https://github.com/verlab/accelerated_features) (Apache-2.0)

# Text-Prompted Segmentation

### CLIPSeg

[CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined) (CVPR 2022) **open-vocabulary
segmentation**: type what to segment ("a cat", "the sky") and get a mask — no fixed class list. CLIP
text + vision encoders run on the CompiledModel **GPU**; the tiny decoder runs on **CPU** (its
4-head/head_dim-16 attention fp16-miscomputes on Mali — the vision encoder's 12-head/head_dim-64
attention survives at 0.998).

**On-device (Pixel 8a — verified):** text **761/761** GPU (~8.7 ms) + vision **613/613** GPU
(~8.2 ms) + decoder CPU (exact); end-to-end device-vs-PyTorch logits corr **0.99998**, mask IoU
**0.9986**. Re-authoring: qkv-3D-BMM attention, quick-GELU, baked interpolated pos-embed,
⭐`safe_ln_up` (up-scaled LayerNorm so the eps stays fp16-normal), `convT4x4` exact ConvTranspose.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| CLIPSeg rd64 (text+vision+decoder) | [HF: litert-community/CLIPSeg-rd64-LiteRT](https://huggingface.co/litert-community) | 76+147 MB FP16 + 3 MB decoder | image + prompt → mask [352,352] | GPU + CPU |

**Sample app**: [clipseg/](clipseg/) — pick image, type prompt, red mask overlay.

**Original project**: [CIDAS/clipseg-rd64-refined](https://huggingface.co/CIDAS/clipseg-rd64-refined) (Apache-2.0)

# Image tagging

### RAM++ (Recognize Anything Plus)

[RAM++](https://github.com/xinyu1205/recognize-anything) (Apache-2.0) **open-vocabulary multi-label
tagging**: a photo in, the recognized tags out (from a 4,585-tag vocabulary; per-tag sigmoid, no
fixed class head). Swin-L encoder stages 0-2 and the Query2Label tag head run on the CompiledModel
**GPU**; the last Swin stage and the 479 MB frozen tag bank run on **CPU**.

**On-device (Pixel 8a, Tensor G3 — verified):** Swin 0-2 GPU (corr 0.998) + stage-3/reweight CPU
(exact) + tag head GPU (corr 0.9987, ~270 ms); the photo the sample bundled before (a dog on a couch) → 14 tags in **~2 s**, all correct. On a Galaxy S26 the current bundled picture got 13 tags.
⭐**New Mali finding**: Swin-L stage 3 fp16-miscomputes on the GPU delegate — not head_dim (stage 2
shares head_dim 32) and not overflow (fp16-round sim = 0.99999997), but **fp16 matmul accumulation**
in the deep, high-magnitude (absmax 847) blocks; the 6144-wide fc2 / 48-head attention accumulate in
fp16, so those 2 blocks go to CPU. Reweight bakes the tag bank once as fp16 (229 MB, not 686 MB).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| RAM++ (Swin 0-2 / stage-3 / reweight / tag head) | [HF: litert-community/RAM-Plus-LiteRT](https://huggingface.co/litert-community) | ~769 MB FP16 (4 graphs) | image [1,3,384,384] → tags | GPU + CPU |

**Sample app**: [ram/](ram/) — pick a photo (or the bundled sample) → recognized tags.

**Original project**: [xinyu1205/recognize-anything](https://github.com/xinyu1205/recognize-anything) (Apache-2.0)

# Image quality

### NIMA (Neural Image Assessment)

[NIMA](https://github.com/idealo/image-quality-assessment) (idealo, Apache-2.0) scores a photo's
quality **1-10**. Two MobileNet models — **aesthetic** (AVA) and **technical** (TID2013) — each
predict a 10-bin score distribution (the score is its mean). Both run **fully on the CompiledModel
GPU** — a pure CNN, so it converts straight through `tf.lite` with no re-authoring.

**On-device (Pixel 8a, Tensor G3 — verified):** both models ~173 ms on the GPU delegate;
tflite-vs-Keras score parity **0.999998** (aesthetic) / **0.999915** (technical). 10-bin distribution
is the graph output; the 1-10 mean is host-side.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| NIMA aesthetic + technical | [HF: litert-community/NIMA-LiteRT](https://huggingface.co/litert-community) | 6.4 MB FP16 each | image [1,224,224,3] → dist [10] | GPU |

**Sample app**: [nima/](nima/) — pick a photo → aesthetic + technical score.

**Original project**: [idealo/image-quality-assessment](https://github.com/idealo/image-quality-assessment) (Apache-2.0)

# Image Classification

### Vision-RWKV (VRWKV-S)

The first **RWKV-style vision backbone running fully on the LiteRT `CompiledModel` GPU** — the vision companion to the RWKV-7 language model in [Text Generation](#rwkv-7-world-01b). [Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV) (ICLR 2025) swaps softmax self-attention for a **bidirectional WKV** linear-attention scan; this is the VRWKV-S ImageNet-1K classifier (80.1% top-1). ~28 ms/inference on a Pixel 8a.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| VRWKV-S (ImageNet-1K) | [vrwkv_s_fp16.tflite](https://huggingface.co/litert-community/Vision-RWKV-S-LiteRT) | 48 MB | Float32 `image[1,3,224,224]` NCHW (ImageNet-norm) + `dist[1,1,196,196]` | Float32 `logits[1,1000]` | [OpenGVLab/Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV) | [Apache-2.0](https://github.com/OpenGVLab/Vision-RWKV/blob/master/LICENSE) | [vrwkv/](vrwkv/) |

**Preprocessing**: resize (short edge 256) → center-crop 224 → ImageNet normalization, NCHW. The second input is the constant token-distance matrix `dist[t,i] = |t-i|` (see below).

**Conversion** (`vrwkv/scripts/build_vrwkv.py`, litert-torch): the bidirectional WKV (a CUDA kernel) is re-authored exactly — for the fixed 196-token grid it is a per-channel decay-biased attention `softmax_i(k[c,i] − (decay[c]/T)|t−i| + (first[c]/T)δ) · v`, i.e. plain 4D `softmax` + `matmul`, **no sequential scan**. ⭐The `[C,T,T]` decay bias `w·dist` would be const-folded into a 59 MB-per-block flatbuffer constant (an unshippable 1.5 GB model that fp16 can't shrink), so the token-distance matrix is fed as a **runtime input** (`eye = relu(1 − dist)`) and the bias is computed live → 48 MB. VRWKV-S is post-norm (LayerScale baked into the following norm); q-shift is pad+slice+concat (≤4D). Result: **1371/1371 nodes on the delegate, 1 partition**; device fp16 top-1 matches desktop fp32 (logits corr 0.9989).

**Sample app**: [vrwkv/](vrwkv/) — pick a photo → top-5 ImageNet predictions.

# Fine-Grained Classification

### PlantNet-300K (1081 plant species)

Identify **1081 plant species** from a photo, fully on the LiteRT `CompiledModel` GPU. A [PlantNet-300K](https://github.com/plantnet/PlantNet-300K) (NeurIPS 2021) ResNet18 — the first fine-grained classifier in this zoo. ~16 ms/frame on a Pixel 8a.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| PlantNet-300K ResNet18 | [plantnet.tflite](https://huggingface.co/litert-community/PlantNet-300K-ResNet18-LiteRT) | 47 MB | Float32 [1, 3, 224, 224] NCHW (ImageNet-norm) | Float32 [1, 1081] logits | [plantnet/PlantNet-300K](https://github.com/plantnet/PlantNet-300K) ([cpoisson/plantnet300k-resnet18](https://huggingface.co/cpoisson/plantnet300k-resnet18)) | [Apache-2.0](https://huggingface.co/cpoisson/plantnet300k-resnet18) | [plantnet/](plantnet/) |

**Preprocessing**: RGB, center-crop → resize 224×224, ImageNet normalization, NCHW. **Labels**: class index `i` → the `i`-th species when PlantNet-300K species-id strings are sorted (torchvision `ImageFolder` order).

**Conversion** (`plantnet/scripts/build_plantnet.py`, litert-torch): plain torchvision ResNet18 → fully GPU-compatible (**37/37 nodes on the delegate, 1 partition**; device corr 0.99999, top-1 match) with **one patch** — the ResNet stem `MaxPool2d(padding=1)` lowers to a `-inf` PADV2 (`PADV2: src has wrong size` on Mali), replaced by an explicit 0-pad + unpadded maxpool (exact post-ReLU). CPU-exact vs PyTorch (corr 0.99999999999).

**Sample app**: [plantnet/](plantnet/) — camera → PlantNet-300K GPU → top-5 species (Latin names).

# Face

### 3DDFA_V2 (3D face alignment)

[3DDFA_V2](https://github.com/cleardusk/3DDFA_V2) (ECCV 2020, MIT) fits a **3D morphable face model**
to a photo: a MobileNetV1 regresses **62 3DMM parameters** (pose + 40 shape + 10 expression) on the
CompiledModel **GPU**; the 68 3D face landmarks (and a dense mesh) are reconstructed from the BFM
bases host-side. A pure CNN — converts through litert-torch with no re-authoring.

**On-device (Pixel 8a, Tensor G3 — verified):** fp16 tflite-vs-PyTorch 62-param corr **0.999999**,
reconstructed landmarks match to **0.02 px**; 68 landmarks in well under a second. Kotlin-port gotchas:
the model wants **cv2 BGR** input, the BFM bases are **interleaved** (`reshape(3,-1, order='F')`), and
`android.media.FaceDetector` needs an even width.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| 3DDFA_V2 MobileNetV1 | [HF: litert-community/3DDFA-V2-LiteRT](https://huggingface.co/litert-community) | 6.3 MB FP16 | crop [1,3,120,120] → 62 params → 68 landmarks | GPU |

**Sample app**: [tddfa/](tddfa/) — pick a frontal-face photo → 68 3D landmarks.

**Original project**: [cleardusk/3DDFA_V2](https://github.com/cleardusk/3DDFA_V2) (MIT)

### BiSeNet (face parsing)

Real-time **face parsing** running fully on the LiteRT `CompiledModel` GPU. [BiSeNet](https://arxiv.org/abs/1808.00897) ([zllrunning/face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch)) segments a face into the **19 CelebAMask-HQ classes** (skin, brows, eyes, nose, lips, ears, hair, hat, glasses, neck, cloth, …) for AR / beauty / makeup. ~22 ms/frame on a Pixel 8a. Pure CNN (ResNet18 backbone).

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| BiSeNet | [faceparsing.tflite](https://huggingface.co/litert-community/BiSeNet-Face-Parsing-LiteRT) | 53 MB | Float32 [1, 3, 512, 512] NCHW (ImageNet-norm) | Float32 [1, 19, 512, 512] logits | [zllrunning/face-parsing.PyTorch](https://github.com/zllrunning/face-parsing.PyTorch) | [MIT](https://github.com/zllrunning/face-parsing.PyTorch/blob/master/LICENSE) | [faceparsing/](faceparsing/) |

**Conversion** (`faceparsing/scripts/build_faceparsing.py`, litert-torch): 3 re-authoring patches → fully GPU-compatible (**74/74 nodes on the delegate, 1 partition**; device corr 0.99999, argmax 99.96% vs PyTorch): (1) `align_corners=True`→`False`; (2) global `avg_pool2d(x, x.size()[2:])`→`mean([2,3])` (Mali rejects a full-spatial-kernel `AVERAGE_POOL_2D`); (3) **ZeroPadMaxPool** — the ResNet stem `MaxPool2d(padding=1)` lowers to a `-inf` PADV2 (`PADV2: src has wrong size` on Mali), replaced by an explicit 0-pad + unpadded maxpool (exact since the input is post-ReLU ≥ 0). These are **on-device-only** rejections — the op inventory is clean and CPU parity is 1.0, but the GPU delegate won't compile without them. CPU-exact vs PyTorch (corr 0.99999999999).

**Sample app**: [faceparsing/](faceparsing/) — front camera → BiSeNet GPU → 19-class CelebAMask face-part overlay.

### HSEmotion (facial emotion recognition)

Recognize the **8 AffectNet emotions** (anger, contempt, disgust, fear, happiness, neutral, sadness, surprise) from a face, fully on the LiteRT `CompiledModel` GPU. [HSEmotion](https://github.com/av-savchenko/face-emotion-recognition) (EmotiEffLib, Apache-2.0) is an EfficientNet-B0 fine-tuned on AffectNet — the first emotion classifier in this zoo. ~2 ms/inference on a Pixel 8a.

| Model | Download Link | Size | Input | Output | Original Project | License | Sample App |
| ----- | ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| HSEmotion EfficientNet-B0 | [hsemotion_b0_fp16.tflite](https://huggingface.co/litert-community/HSEmotion-B0-LiteRT) | 8 MB | Float32 [1, 3, 224, 224] NCHW (ImageNet-norm) | Float32 [1, 8] emotion logits | [av-savchenko/face-emotion-recognition](https://github.com/av-savchenko/face-emotion-recognition) | [Apache-2.0](https://github.com/av-savchenko/face-emotion-recognition/blob/main/LICENSE) | [hsemotion/](hsemotion/) |

**Preprocessing**: detect + crop the face (the app uses the built-in `android.media.FaceDetector`), resize 224×224, ImageNet normalization, NCHW.

**Conversion** (`hsemotion/scripts/build_hsemotion.py`, litert-torch): the released weights are an **old-timm pickle** whose forward is broken under current timm, so the state dict is lifted into a fresh timm `tf_efficientnet_b0` (`classifier.0.*`→`classifier.*`) with a working forward. ⭐The one GPU fix — the **SqueezeExcite global mean** `x.mean((2,3))` over the 112×112 stem map is a single fp16 reduction whose partial sum overflows 65504 → **all-NaN device output** (the delegate computes it in fp16 even for an fp32 graph); replaced by a **hierarchical mean** (`avg_pool2d` over equal-size tiling windows ≤ 49 elements — mathematically identical, fp16-safe). Result: **342/342 nodes on the delegate, 1 partition**; device fp16 top-1 matches desktop fp32 (logits corr 0.99997). Desktop fp16 CPU corr vs PyTorch 1.0.

**Sample app**: [hsemotion/](hsemotion/) — pick a face photo → detected face + emotion distribution.

# OCR

### PP-OCRv5

[PP-OCRv5](https://github.com/PaddlePaddle/PaddleOCR) (PaddleOCR 2025) text detection + recognition running **fully on CompiledModel GPU**. Detects text regions and reads each line. **No autoregressive decoder** (recognition uses a CTC head), so both stages ride the GPU with no CPU/ONNX fallback — unlike VLM-based OCR (Florence-2/GOT-OCR) whose AR decoder must run on CPU. The sample runs OCR on a bundled image and overlays boxes + recognized text.

**On-device (Pixel 8a, Tensor G3 — verified):** detector **777/777** + recognizer **827/827** nodes on the LiteRT GPU delegate (`LITERT_CL`), ~9 ms each; a 3-line test image read 3/3 correct ("Hello OCR 2026" / "PP-OCRv5 on GPU" / "LiteRT CompiledModel"; an earlier version of the bundled picture, the same lines in another font). On a Snapdragon Galaxy S26 (SM-S942Q) the current picture also read 3/3.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Detection (DBNet) | [HF: litert-community/PP-OCRv5-LiteRT](https://huggingface.co/litert-community/PP-OCRv5-LiteRT) | 10 MB FP16 | image [1,3,640,640] → prob map [1,1,640,640] | CompiledModel GPU |
| Recognition (SVTR+CTC) | (same repo) | 17 MB FP16 | line [1,3,48,320] → logits [1,T,18385] | CompiledModel GPU |

**Pipeline**: image → detector.tflite (GPU) → DB box postprocess (CPU) → crop → recognizer.tflite (GPU) → CTC decode (CPU) → text.

**GPU compatibility**: the detector's DB-head `ConvTranspose2d` are rewritten to a GPU-clean **`ZeroStuffConvT2d`** (2D nearest-upsample × zero-stuff mask + flipped conv2d — the DAC/DA3 zero-stuff trick generalized to 2D; `TRANSPOSE_CONV` is Mali-rejected), and the recognizer's SVTR attention fused-QKV **5D reshape** is split into 4D. Per-graph tflite-vs-torch corr 1.0. Weights via the [PaddleOCR2Pytorch](https://github.com/frotms/PaddleOCR2Pytorch) port (Apache-2.0). See [ppocr/scripts/](ppocr/scripts/).

**Sample app**: [ppocr/](ppocr/) — runs OCR on a bundled image, overlays detected boxes + recognized text.

**Original project**: [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | [Apache-2.0](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE)

# Super Resolution

### Real-ESRGAN x4v3

Real-ESRGAN: Practical image restoration and upscaling. The General-x4v3 variant is a lightweight model (1.21M params) with excellent quality for 4x super resolution.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [real_esrgan_x4v3.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v1/real_esrgan_x4v3.tflite) | 4.7 MB | Float32 [1, 128, 128, 3] NHWC | Float32 [1, 512, 512, 3] NHWC | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | [BSD-3-Clause](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE) | [real-esrgan/](real-esrgan/) |

**Output format**: `[1, 512, 512, 3]` — 4x upscaled RGB image (0-1 range).

**Preprocessing**: RGB normalized to 0-1 (divide by 255). For images larger than 128x128, process as overlapping tiles and stitch.

### GFPGAN v1.4 (Blind Face Restoration)

GFPGAN (TencentARC): restores degraded / low-quality faces using a StyleGAN2 generative facial prior, running **fully on CompiledModel GPU**. Converted with **litert-torch**; the StyleGAN2 `ModulatedConv2d` (a 5D runtime-weight conv, doubly GPU-banned) is rewritten to an exact 4D form (modulation → input channel-scale + constant conv; demod → a constant `(c_out×c_in)` matmul + `RSQRT`). The demod sum `Σ s²·Wsq` overflows Mali fp16 (style vectors reach |s|~1000 → ~2.3e6 ≫ 65504 → the decoder collapses to a flat color), fixed by normalizing the style by its per-image max before squaring — the scale cancels exactly against the demod, so the device output matches desktop fp32. The app detects the face with **YuNet** and FFHQ-aligns it before restoration (the StyleGAN prior mangles the mouth on off-template crops). Device-verified on Pixel 8a: `551/551 LITERT_CL`, fully GPU, ~1.2 s/face.

| Model | Size (fp16) | Input | Output | Original Project | License | Sample App |
| ----- | ----------- | ----- | ------ | ---------------- | ------- | ---------- |
| GFPGAN v1.4 | 431 MB | Float32 [1, 3, 512, 512] NCHW, [-1,1] | Float32 [1, 3, 512, 512] NCHW, [-1,1] | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN) | [Apache-2.0](https://github.com/TencentARC/GFPGAN/blob/master/LICENSE) | [gfpgan/](gfpgan/) |

**Output format**: `[1, 3, 512, 512]` NCHW restored face in [-1,1] → denormalize `(x+1)*127.5`.

**Preprocessing**: detect 5 face landmarks (YuNet), similarity-warp to the facexlib 512 template, then normalize to [-1,1] (`x/127.5 - 1`). See [litert-community/GFPGAN-v1.4-LiteRT](https://huggingface.co/litert-community/GFPGAN-v1.4-LiteRT).

# Text-to-Image

### iris-3b Turbo

[iris-3b](https://huggingface.co/speridlabs/iris-3b) (Speridlabs, Apache-2.0) draws in **pixel space**: a 3B diffusion transformer with no VAE, its Turbo checkpoint distilled to 4 steps with no classifier-free guidance, conditioned on 12 hidden-state taps of the Qwen3-VL-4B-Instruct text encoder. Here every model stage is a LiteRT graph on `Accelerator.GPU` at FP32 — 12 text encoder graphs, the text adapter, and 7 graphs per step — and the phone makes a 768×768 image from a text prompt. In the sample app, the first image took **212.6 s** on a Galaxy S26 and **468.8 s** on a Pixel 8a (each the app's first image after the install, thermal status 0 at the start).

<img src="iris3b/docs/app_pixel8a.png" width="300"> <br> *The sample app on a Pixel 8a: "a cozy wooden cabin in a snowy pine forest at night, warm light in the windows", seed 7, 508.3 s (its first image after the install, with the screen being recorded).*

| Graph | Role | fp16-weight size | I/O |
| ----- | ---- | ---- | --- |
| `iris_te_c00..c11_f16w` | Qwen3-VL-4B decoder layers 1–2, then 3 per graph up to 35 (one tap each) | 0.40 / 0.61 GB (c00 / each other) | `[1,334,2560], [1,32,334,334], [1,1,334,128], [1,1,334,128] → [1,334,2560]` |
| `iris_dit_adapter_f16w_dit` | text adapter: 12 taps → 300 tokens, once per prompt | 0.50 GB | `[1,1,3600,2560], [1,20,300,300], [1,300,2560] → [1,300,2560]` |
| `iris_dit_dual0..2_f16w_dit` | 3 + 3 + 2 dual-stream blocks (dual0 embeds the patches) | 0.91 / 0.90 / 0.60 GB | dual0 `[1,1,2304,768], [1,300,2560], [1,2604,1,64], [1,2604,1,64], [1,36,2560] → [1,2304,2560], [1,300,2560]`; dual1 takes `[1,2304,2560]` first, the rest the same; dual2 takes `[1,2304,2560]` first and `[1,24,2560]` last, the rest the same |
| `iris_dit_single0..2_f16w_dit` | 6 + 6 + 4 single-stream blocks | 0.90 / 0.90 / 0.60 GB | single0 / single1 `[1,2604,2560], [1,2604,1,64], [1,2604,1,64], [1,36,2560] → [1,2604,2560]`; single2 takes `[1,24,2560]` last, the rest the same |
| `iris_dit_pixel_f16w_dit` | pixel stage: the velocity of every pixel | 0.47 GB | `[1,2304,2560], [1,1,2560], [1,2304,256,3], [1,2304,256,16], [1,2304,1,64], [1,2304,1,64] → [1,2304,256,3]` |

The fully-connected weights are fp16 constants with a `DEQUANTIZE` in front (litert-torch's `full_fp16_recipe`), so the 20 graphs take 12.87 GB, half of fp32; activations stay fp32 and the GPU runs at FP32. The checkpoint is bf16, which fp16 holds exactly apart from values smaller than 2^-17 in magnitude and the adapter's attention-query rows (not bf16 values in the exported fp32 graph), which are rounded. The image matches the upstream PyTorch pipeline run entirely in fp32, from the same starting noise, through the sample app's Generate path: PSNR 106.84 / 74.02 / 72.57 dB on the Galaxy S26 and 106.76 / 70.92 / 73.09 dB on the Pixel 8a (an English, a punctuation-and-digits and a Japanese prompt).

⭐ **Lower precision does not hold this model's image.** fp16 GPU compute, int8 weights, or an int8 text encoder each moved some prompts below the bar used here (PSNR ≥ 35 dB and SSIM ≥ 0.98 against the all-fp32 image), and so does upstream's own default (a bf16 text encoder). Only fp32 compute with the checkpoint's own weight values keeps all three prompts above it. On the NPU of the Galaxy S26, the float versions (fp32 weights) of the first text-encoder graph and of the pixel stage, a one-layer text-encoder probe and a one-block transformer probe each went on whole (one partition), but the NPU computes in fp16 and the transformer block's output had non-finite values, so there is no NPU path.

⭐ **Memory on the Pixel 8a**: each graph is compiled for its run and closed again (one graph's weights in memory at a time). Free memory goes from 3.6–3.8 GiB before an image to 288–444 MiB at its lowest, and Android's low-memory killer closes 116–169 other processes during each image; the app was never killed. The app reads free memory every 200 ms and stops before the next graph below 200,000 kB (about 195 MiB).

**Model files**: [litert-community/iris-3b-Turbo-LiteRT](https://huggingface.co/litert-community/iris-3b-Turbo-LiteRT) (24 files, 13.7 GB, with a one-file Python reference pipeline on LiteRT `CompiledModel`).

**Sample app**: [iris3b/](iris3b/) — type a prompt (or tap an example), Generate; the tokenizer (Kotlin port), the embedding lookup, the masks and the sampler run on the host, every graph on the GPU. `install_to_device.sh` streams the 24 files into the app's private storage.

# Monocular Geometry Estimation

### Idol (speridlabs/idol + idol-turbo)

Idol turns one photo of an object into a 3D Gaussian splat that you can turn around, including the sides the picture never showed. On the phone it runs as fixed-shape graphs plus host glue: the author's BiRefNet background remover (LiteRT CPU), the DINOv3 ViT-H+/16 and FLUX.2 VAE encoders, the denoiser with the idol-turbo LoRA (5 guidance-free steps), the octree decoder and the Gaussian decoder (LiteRT GPU). The Hub repo holds two forms: the default (65,536 Gaussians, 20 graphs, GPU FP16; the denoiser's 22 middle blocks share one graph and the Gaussian decoder's six middle graphs another, each block's weights copied in before its call) and the first release's in `262k/` (262,144 Gaussians, the author's default size, 46 graphs, GPU FP16 with fp32 accumulation).

Converted via **litert-torch** from re-authored modules, each checked against the author's PyTorch pipeline on three fixed inputs (thresholds in [idol/CONTRACT.md](idol/CONTRACT.md), fixed before any run). Two rewrites carry the accuracy: attention over 4,096 keys or more sums the product of the attention weights and the values over key chunks of 1,024 after centring the values (one fp16 sum over 8,192 keys lost 18 %), and BiRefNet's 20 deformable convolutions become a gather with bilinear weights and one matmul (5.5e-6 from the author's map; the gather has no GPU kernel, so BiRefNet runs on the CPU). The gathers run in row tiles, each tile's offsets waiting on the previous tile's output: without that wait the CPU runtime ran every tile's gather before using any of them and the first export ran out of memory on the Galaxy S26. On a Galaxy S26 the sample app makes the splat in 158 s with the default form and in 267 s with the `262k/` form (the first photo after start on a cool phone); rendered from four sides, the phone's splats match the author's default at a PSNR of 32.3–34.4 dB (default form) and 41.4–46.6 dB (`262k/`; threshold: 25 dB).

| Stage | Graphs | Runs on | Input | Output |
| ----- | ------ | ------- | ----- | ------ |
| Background removal (BiRefNet) | `bir.tflite` (930 MB) | CompiledModel CPU | image [1, 3, 1024, 1024] (ImageNet-normalised) | sigmoid map [1, 1, 1024, 1024] |
| DINOv3 ViT-H+/16 | `dino_0..3` (gated repo) | CompiledModel GPU | pixels [1, 3, 1024, 1024] in [0, 1], RoPE cos / sin [1, 1, 4101, 64] | feature1 [1, 4101, 1280] |
| FLUX.2 VAE encoder | `vae_0..3`, `vae_attn`, `vae_4` | CompiledModel GPU | pixels | moments [1, 64, 128, 128] |
| Denoiser + turbo LoRA (x5 steps) | `den_ctx`, `den_in`, `den_joint_00`, `den_joint_mid` (blocks 1–22, weights from `den_joint_w.f32`), `den_joint_23` (`262k/`: `den_joint_00..23`) | CompiledModel GPU | latent [1, 8192, 16], camera [1, 1, 5], both image features | latent velocity [1, 8192, 16], camera velocity [1, 1, 5] |
| Octree decoder (8 levels) | `oct` (one graph, 5 signatures by row count: 64 to 8,192) | CompiledModel GPU | cells, latent | child probabilities |
| Gaussian decoder | `gs_0`, `gs_mid` (graphs 1–6, weights from `gs_w.f32`), `gs_7` (`262k/`: `gs_0..7`) | CompiledModel GPU | anchors [1, 2048, 3] (`262k/`: [1, 8192, 3]), latent | 32 Gaussians per anchor |

**Host side** (Python reference `idol/scripts/idol_runner.py` + `idol_glue.py`, Kotlin in the app): the author's preprocessing (short side 1024, alpha, 3×3 min filter, square crop, composite on black), the Euler loop, octree sampling, Gaussian activation and the PLY writer.

**Sample app**: [idol/](idol/) — pick a photo or take one, watch each stage, then turn the splat around in a WebView viewer ([antimatter15/splat](https://github.com/antimatter15/splat), MIT).

**Recipe**: [docs/IMAGE_TO_3D_ON_PHONE_GPU.md](docs/IMAGE_TO_3D_ON_PHONE_GPU.md) — one graph for a stack of same-shape blocks, and phone timings from the same starting temperature.

**Original project**: [speridlabs/idol](https://huggingface.co/speridlabs/idol) | Apache-2.0 (DINOv3: DINOv3 License; BiRefNet: MIT)

### MoGe-2 ViT-S

MoGe-2 (CVPR'25 Oral): Accurate monocular geometry estimation from a single image. Outputs an affine 3D point map, surface normals, confidence mask, and metric scale — all in a single forward pass. Based on DINOv2 ViT-S backbone with a multi-scale ConvStack decoder.

Converted via **litert-torch** with five GPU-compat patches: DINOv2 attention rewrite (4D slice instead of 5D stack+unbind), encoder output add instead of stack+sum, baked position embeddings (eliminates GATHER_ND from bicubic interpolation), replicate→zeros Conv2d padding, and bicubic→bilinear interpolation.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [moge.tflite](https://github.com/john-rocky/LiteRT-Models/releases/download/v3/moge.tflite) | 136 MB | Float32 [1, 3, 448, 448] NCHW | Points [1,448,448,3] + Normal [1,448,448,3] + Mask [1,448,448,1] + Scale [1,1,1,1] | [microsoft/MoGe](https://github.com/microsoft/MoGe) | [MIT](https://github.com/microsoft/MoGe/blob/main/LICENSE) (DINOv2: Apache-2.0) | [moge/](moge/) |

**Preprocessing**: RGB normalized to 0-1 (divide by 255). NCHW planar layout. The DINOv2 encoder applies ImageNet normalization internally.

**Output format**: Four tensors:
- `points [1, 448, 448, 3]` — affine point map after exp remap (`xy * exp(z), exp(z)`)
- `normal [1, 448, 448, 3]` — L2-normalized surface normals (visualize as `(n + 1) / 2 * 255`)
- `mask [1, 448, 448, 1]` — sigmoid confidence (>0.5 = valid)
- `scale [1, 1, 1, 1]` — metric scale factor (multiply points/depth for metric units)

**Sample app**: [moge/](moge/) — Image picker + four visualization modes: normal map (RGB), depth heatmap (turbo colormap), 3D point cloud (touch-rotatable OpenGL ES), and geometry info overlay.

**Original project**: [microsoft/MoGe](https://github.com/microsoft/MoGe) | [MIT](https://github.com/microsoft/MoGe/blob/main/LICENSE)

### Depth Anything 3 ViT-S (Small)

Depth Anything 3 (ByteDance-Seed, 2025): monocular depth from a single RGB image. DINOv2 ViT-S + RoPE backbone with a DPT/DualDPT depth head.

Converted via **litert-torch** with nine GPU-compat patches: RoPE data-dependent int → constant, fused-QKV → 4D attention, **LayerScale folded into the preceding Linear** (the LayerScale MUL otherwise mis-lays-out the token dim on the GPU delegate), baked bicubic `pos_embed`, **ConvTranspose2d → zero-stuff + Conv2d** (exact, since Pixel 8a rejects `TRANSPOSE_CONV`), `align_corners`→False, camera-token in-place assign → `cat` (avoids `SELECT_V2`). Processed at **native aspect** — a square letterbox drops fidelity from corr 0.9994 to 0.977 (padding leaks through global attention).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [da3_small_gpu_fp16.tflite](https://huggingface.co/mlboydaisuke/Depth-Anything-3-Small-LiteRT) | 55 MB | Float32 [1, 3, 896, 504] NCHW | Depth [1, 1, 896, 504] | [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | [Apache-2.0](https://github.com/ByteDance-Seed/Depth-Anything-3) | [da3/](da3/) |

**Preprocessing**: resize to 504×896 (W×H), divide by 255, ImageNet mean/std `[0.485,0.456,0.406]`/`[0.229,0.224,0.225]`, NCHW planar.

**Fidelity**: Pearson corr **0.99948** vs the official PyTorch DA3-Small pipeline. FP16 is not a factor (FP32≡FP16); the residual ~0.05% is the DPT-head `align_corners=True→False` change, forced because the GPU delegate bans `align_corners=True` resize — an irreducible mobile-GPU constraint. Pixel 8a GPU ~1.8 s/image.

**Sample app**: [da3/](da3/) — loads a bundled image, runs CompiledModel GPU inference, shows input | depth.

**Original project**: [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) | Apache-2.0

### Metric3D v2 ViT-S

Metric3D v2 (CVPR/TPAMI 2024): **metric** (absolute, in-meters) monocular depth from a single RGB image — a different output domain from Depth Anything (relative) / MoGe (affine) / DSINE (normals). DINOv2 ViT-S/14 + register tokens encoder with a **RAFT-DPT** iterative decoder (4 iters). Runs **fully on the GPU** (encoder *and* RAFT decoder) — `2447/2447` LITERT_CL on a Pixel 8a, ~44 ms, depth corr **0.96** vs the original.

Converted via **litert-torch** at a fixed 448×448. Encoder = the MoGe-2 DINOv2 ViT-S suite (fused-QKV→4D attention, LayerScale baked into Linear, baked pos-embed). RAFT decoder re-authoring: the **convex upsample (6/7-D)** → a **depth-to-space `ZeroStuffConvT2d`** (16 softmax-over-9 subpixel combines → fixed `ConvTranspose2d(96→6,k4,s4)`); the naive nearest-upsample + in-block mask gives correct desktop output but **corr 0.57 on Mali** (ML Drift `RESIZE_NEAREST` half-pixel differs at non-stride positions) — `ZeroStuffConvT2d` masks only stride-aligned positions and places the offset via the conv kernel. **GELU → accurate tanh approximation, not `x·sigmoid(1.702x)`**: at the coarse top of the 0.1–200 m log-depth bins the sigmoid error collapses depth corr to 0.51; the tanh form restores 0.96. `Token2Feature ConvTranspose2d` → `ZeroStuffConvT2d`; `elu`→SELECT-free; the DPT `ConvBlock`'s `inplace=True` leading ReLU mutates the residual (`relu(x)+convs`) and is replicated exactly.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [metric3d_fp16.tflite](https://huggingface.co/mlboydaisuke/Metric3D-v2-LiteRT) | 78 MB | Float32 [1, 3, 448, 448] NCHW | Depth [1, 1, 448, 448] (meters) | [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D) | [BSD-2-Clause](https://github.com/YvanYin/Metric3D/blob/main/LICENSE) (DINOv2: Apache-2.0) | [metric3d/](metric3d/) |

**Preprocessing**: center-crop to square, resize to 448×448, ImageNet normalize in 0–255 scale `(px − [123.675,116.28,103.53]) / [58.395,57.12,57.375]`, NCHW planar. Output is canonical-camera metric depth; multiply by `fx/1000` for a calibrated camera.

**Sample app**: [metric3d/](metric3d/) — image picker + depth colormap with near/far metric range.

**Original project**: [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D) | BSD-2-Clause

### TIPSv2-B/14 DPT (depth, normals, segmentation)

TIPSv2 (Google DeepMind, CVPR 2026): a DINOv2-style ViT-B/14 vision-language backbone with three DPT heads on the frozen backbone — **metric depth** and **surface normals** (NYU Depth V2) and **ADE20K semantic segmentation** (150 classes). One GPU graph returns all three; ~0.9 s/image on Pixel 8a for the full set. First multi-task dense-prediction model in this zoo.

Re-authored GPU-clean via **litert-torch** with exact rewrites: fused-QKV → 4D attention, LayerScale baked, SafeLayerNorm, tanh-GELU (the only approximation), readout `cat+expand` → split Linear, ConvTranspose2d → zero-stuff + Conv2d, the DPT `align_corners=True` ×2 upsample → **two constant-RHS matmuls** (exact). The **depth decoder's activations reach ~1e8** (fp16 overflow → constant output on the GPU): its ReLU/affine chain ends in a scale-invariant normalisation, so power-of-2 scales are folded into the weights/biases to keep every stage ≲100 — bit-exact in fp32.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [tipsv2_b14_dpt_fp16.tflite](https://huggingface.co/litert-community/TIPSv2-B14-DPT-LiteRT) | 318 MB | Float32 [1, 3, 448, 448] NCHW, RGB [0,1] | Depth [1,1,448,448] (m) + Normals [1,3,448,448] + Seg logits [1,150,256,256] | [google/tipsv2-b14-dpt](https://huggingface.co/google/tipsv2-b14-dpt) | [Apache-2.0](https://huggingface.co/google/tipsv2-b14-dpt) | [tipsv2/](tipsv2/) |

**Preprocessing**: resize/letterbox to 448×448, divide by 255 — **no mean/std normalization**, NCHW planar. **Decode**: depth is metric (0.001–10 m bins); normals are unit vectors (`(n+1)/2` → RGB); seg = `argmax` over the 150 channels at the head's 256×256 grid, nearest-upscale.

**Fidelity**: vs the official PyTorch `google/tipsv2-b14-dpt`: depth corr 0.999998, normals 0.999999, seg argmax agreement 99.96 %. Pixel 8a GPU (fp16, 1434/1434 ops `LITERT_CL`): depth 0.99986, normals 0.99990, seg argmax 99.3 %.

**Sample app**: [tipsv2/](tipsv2/) — photo picker → input | depth, normals | segmentation + ADE20K legend. Model staged via `scripts/install_to_device.sh` (318 MB).

**Original project**: [google/tipsv2-b14](https://huggingface.co/google/tipsv2-b14) · [arXiv 2604.12012](https://arxiv.org/abs/2604.12012) | Apache-2.0

# Face Detection

### YuNet

[YuNet](https://github.com/ShiqiYu/libfacedetection) (ShiqiYu/libfacedetection, BSD-3-Clause): a tiny, fast **face detector** (faces + 5 landmarks). At **0.076 M params / 0.3 MB fp16** it is the **smallest model in this repo**. Runs **fully on the GPU** (`146/146` LITERT_CL on a Pixel 8a, **~4 ms** at 640×640, device-vs-PyTorch corr **0.9999**).

Pure CNN (depthwise-separable `ConvDPUnit`) + a **nearest-upsample** neck (→ `RESIZE_NEAREST_NEIGHBOR`, no transposed conv); non-padded `MaxPool` (no `PADV2`). No re-authoring — banned ops NONE, ≤4D. The head's `permute/reshape/sigmoid` per stride is baked in (12 outputs: cls/obj/bbox/kps × strides {8,16,32}); decode (priors + center/exp box + landmarks + NMS) runs in the app.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [yunet_fp16.tflite](https://huggingface.co/litert-community/YuNet-Face-LiteRT) | 0.3 MB | Float32 [1, 3, 640, 640] NCHW (BGR, 0-255) | 12 × (cls/obj/bbox/kps per stride) | [ShiqiYu/libfacedetection](https://github.com/ShiqiYu/libfacedetection) | [BSD-3-Clause](https://github.com/ShiqiYu/libfacedetection/blob/master/LICENSE) | [yunet/](yunet/) |

**Decode**: score = `cls·obj`; box = `center + exp(wh)·stride`; 5 landmarks; NMS (IoU 0.45). **Preprocessing**: letterbox to 640×640, **BGR, 0-255 (no normalization)**.

**Sample app**: [yunet/](yunet/) — image picker + face boxes + 5 landmarks.


### RTMPose-Face (WFLW, 98-point face alignment)

[RTMPose](https://github.com/open-mmlab/mmpose) (mmpose, Apache-2.0) **face alignment** trained on **WFLW**: **98 dense facial landmarks** (contour, eyebrows, eyes, nose, mouth, pupils) — the dense complement to YuNet's 5 points (detect a face, then align). The **same model family** as RTMPose-s above; only the config/checkpoint change to WFLW, and the two Mali fixes (SafeRMSNorm + GAU broadcast-reduce) transfer **unchanged**. Runs **fully on the GPU** (`333/333` LITERT_CL on a Pixel 8a, **~4 ms**, device-vs-PyTorch SimCC corr **0.9995**).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [rtm_face_fp16.tflite](https://huggingface.co/litert-community/RTMPose-Face-WFLW-LiteRT) | 33.6 MB | Float32 [1, 3, 256, 256] NCHW | simcc_x [1,98,512], simcc_y [1,98,512] | [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | [Apache-2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) | [rtmface/](rtmface/) |

**Output**: output[0] = simcc_x, output[1] = simcc_y; each landmark = `argmax` over its 1D SimCC (bins = pixels × 2). **Preprocessing**: center-crop to a face, resize 256×256, mmpose mean/std (RGB, 0-255).

**Sample app**: [rtmface/](rtmface/) — image picker + 98-point face mesh.

# Gaze Estimation

### L2CS-Net

[L2CS-Net](https://github.com/Ahmednull/L2CS-Net) (Ahmednull, MIT): **gaze estimation** — predicts where a centered face is looking (yaw/pitch), for attention/AR/accessibility. ResNet50 backbone trained on Gaze360. Runs **fully on the GPU** (`139/139` LITERT_CL on a Pixel 8a, **~3 ms**, fp16 **47.9 MB**, device-vs-PyTorch corr **0.9999**).

Converted via **litert-torch** with the two ResNet fixes: the stem `MaxPool2d(3,s2,p1)` → **zero-pad + valid max-pool** (PyTorch's max-pool pads with `-inf` → a `PADV2` the Mali delegate won't delegate; since the pool follows a ReLU, a 0-pad is exactly equivalent → `PAD`), and the global `AdaptiveAvgPool2d(1)` → `mean(3).mean(2)`. The angle-bin softmax is baked in.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [gaze_fp16.tflite](https://huggingface.co/litert-community/L2CS-Gaze360-LiteRT) | 47.9 MB | Float32 [1, 3, 448, 448] NCHW | yaw [1,90], pitch [1,90] (softmax bins) | [Ahmednull/L2CS-Net](https://github.com/Ahmednull/L2CS-Net) | [MIT](https://github.com/Ahmednull/L2CS-Net/blob/main/LICENSE) | [gaze/](gaze/) |

**Output / decode**: 90 angle bins spanning [-180,180]° (4° each); the gaze angle is the softmax expectation `Σ p_i·i · 4 − 180`. **Preprocessing**: center-crop to a (centered) face, resize 448×448, /255, ImageNet mean/std, NCHW.

**Sample app**: [gaze/](gaze/) — image picker + gaze-direction arrow.

# Saliency Prediction

### UniSal

[UniSal](https://github.com/rdroste/unisal) (rdroste, Apache-2.0): **visual saliency** — predicts a heatmap of *where humans look* in an image. MobileNetV2 encoder + bilinear decoder, **3.71 M params**. Runs **fully on the GPU** (`158/158` LITERT_CL on a Pixel 8a, **~3 ms** at 256×256, device-vs-PyTorch corr **0.9998**, **6.5 MB** fp16).

Three numerically-exact GPU fixes: the MobileNetV2 strided subsample `x[..., ::2, ::2]` → `F.avg_pool2d(x, 1, 2)` (same pixels, avoids `GATHER_ND`); the 16 Gaussian prior maps **baked** to constants (size-only; avoids `GATHER_ND`/`BROADCAST_TO`); and the 41×41 Gaussian-smoothing `replicate`-pad → 0-pad. For static images the Bypass-RNN path is used + the SALICON domain pinned.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [unisal_fp16.tflite](https://huggingface.co/litert-community/UniSal-Saliency-LiteRT) | 6.5 MB | Float32 [1, 3, 256, 256] NCHW | saliency [1, 1, 256, 256] | [rdroste/unisal](https://github.com/rdroste/unisal) | [Apache-2.0](https://github.com/rdroste/unisal/blob/master/LICENSE) | [saliency/](saliency/) |

**Preprocessing**: center-crop, resize 256×256, /255, ImageNet mean/std, NCHW. The app min-max normalizes the saliency and overlays a jet heatmap.

**Sample app**: [saliency/](saliency/) — image picker + saliency heatmap overlay.

# Line Detection

### M-LSD-tiny

[M-LSD](https://github.com/navervision/mlsd) (NAVER, AAAI 2022): light-weight real-time **line segment detection** — straight line segments for building edges, document borders, wireframes, and room layout. The **tiny** variant (MobileNetV2 backbone, 0.62M params) runs **fully on the GPU** (`99/99` LITERT_CL on a Pixel 8a, **~2 ms**, device-vs-PyTorch corr **0.997**). At **1.4 MB** fp16 it is the **smallest model in this zoo**.

Converted via **litert-torch** with a single re-authoring: the decoder's `F.interpolate(bilinear, align_corners=True)` → `align_corners=False` (the delegate bans `align_corners=True`). MobileNetV2 has no max-pool (strided convs → no `PADV2`) and the upsample is `RESIZE_BILINEAR` (not a transposed conv) → fully GPU-clean. The output is a "TP map" (center heatmap + displacement); the decode (sigmoid + NMS + displacement → endpoints) runs in the app.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [mlsd_fp16.tflite](https://huggingface.co/litert-community/M-LSD-tiny-LiteRT) | 1.4 MB | Float32 [1, 4, 512, 512] NCHW (RGB + ones) | tpMap [1, 9, 256, 256] | [navervision/mlsd](https://github.com/navervision/mlsd) | [Apache-2.0](https://github.com/navervision/mlsd/blob/master/LICENSE) | [mlsd/](mlsd/) |

**Preprocessing**: resize to 512×512, append a 4th channel of ones, scale `(x/127.5)-1`, NCHW. **Decode**: sigmoid center map → 3×3 max NMS → displacement → endpoints (×2 to 512-space).

**Sample app**: [mlsd/](mlsd/) — image picker + line-segment overlay.

# Style Transfer

### Fast Neural Style (4 styles)

Fast neural **style transfer** ([PyTorch examples](https://github.com/pytorch/examples/tree/main/fast_neural_style) `TransformerNet`, Johnson et al.): applies an artistic style to a photo — **4 styles** (candy / mosaic / rain_princess / udnie), each a **3.5 MB** fp16 graph. Runs **fully on the GPU** (`350/350` LITERT_CL on a Pixel 8a, **~9 ms** @ 256×256, device-vs-PyTorch corr **0.9998–0.9999** for all styles).

Converted via **litert-torch** with three numerically-exact re-authorings: (1) `ReflectionPad2d` → zero-pad (`GATHER_ND` → `PAD`); (2) the large conv activations (≈|5000|) lose fp16 precision on Mali (corr 0.34 at full residency) → **scale the conv weights down (InstanceNorm is scale-invariant → exact)** so the fp16 accumulation stays precise; (3) `InstanceNorm` → **SafeInstanceNorm** (down-scaled-domain spatial reduction, fp16-safe). Upsample is `interpolate(nearest)` (no ZeroStuff).

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [Fast-Neural-Style-LiteRT](https://huggingface.co/litert-community/Fast-Neural-Style-LiteRT) | 3.5 MB ×4 | Float32 [1, 3, 256, 256] NCHW (RGB 0-255) | [1, 3, 256, 256] (RGB 0-255) | [pytorch/examples](https://github.com/pytorch/examples) | [BSD-3-Clause](https://github.com/pytorch/examples/blob/main/LICENSE) | [neuralstyle/](neuralstyle/) |

**Preprocessing**: center-crop, resize to 256×256, RGB 0–255 (no normalization), NCHW. Output 0–255 RGB (clamp).

**Sample app**: [neuralstyle/](neuralstyle/) — image picker + 4 tappable style buttons.

# Low-Light Enhancement

### CPGA-Net

[CPGA-Net](https://github.com/Shyandram/CPGA-Net-Pytorch) (Shyandram, IJPRAI, MIT): **low-light image enhancement** (brighten dark photos) via Channel Prior + Gamma Correction. At **0.025 M params / 0.1 MB fp16** it is the **smallest model in this repo**. Runs **fully on the GPU** (`135/135` LITERT_CL on a Pixel 8a, **~2 ms** at 256×256, device-vs-PyTorch corr **0.99999**).

Three numerically-exact GPU fixes: the gamma correction `x^γ` → `exp(γ·log x)` (avoids the banned `POW`); the CBAM/gamma global pools → `mean(3).mean(2)` and `F.max_pool2d(x,(H,W))`; the dark/bright channel prior stays as `REDUCE_MAX`/`REDUCE_MIN`. The guided-filter post-process is disabled.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [cpga_fp16.tflite](https://huggingface.co/litert-community/CPGA-Net-LowLight-LiteRT) | 0.1 MB | Float32 [1, 3, 256, 256] NCHW ([0,1]) | enhanced [1, 3, 256, 256] ([0,1]) | [Shyandram/CPGA-Net-Pytorch](https://github.com/Shyandram/CPGA-Net-Pytorch) | [MIT](https://github.com/Shyandram/CPGA-Net-Pytorch/blob/main/LICENSE) | [lowlight/](lowlight/) |

**Preprocessing**: center-crop, resize 256×256, RGB scaled to [0,1], NCHW.

**Sample app**: [lowlight/](lowlight/) — image picker + enhanced view (press-and-hold to compare).

# Image Restoration

### NAFNet (deblur)

NAFNet (Nonlinear Activation Free Network, ECCV 2022): image restoration — a U-Net of **NAFBlocks** with **no activation functions at all** (SimpleGate = channel-split multiply). The **GoPro-width32** variant removes motion blur. Pure CNN → runs **fully on the GPU** (`2179/2179` LITERT_CL on a Pixel 8a, ~42 ms at 256×256, device output **== PyTorch corr 1.0**).

Converted via **litert-torch** with three numerically-exact re-authorings: the custom `LayerNorm2d` → an **fp16-safe channel LayerNorm** (NAFNet's residual stream reaches |x|≈175, so the LayerNorm channel-sum `Σ_c(x−μ)²` ~15M **overflows fp16** (max 65504) on the Mali delegate — which computes in fp16 regardless of model dtype — giving a grid artifact; doing the reduction in a down-scaled `x/S` domain and rescaling is exact); the Simplified Channel Attention `AdaptiveAvgPool2d(1)` → `mean(3).mean(2)`; and the upsample `PixelShuffle(2)` → depth-to-space `ZeroStuffConvT2d`.

| Download Link | Size | Input | Output | Original Project | License | Sample App |
| ------------- | ---- | ----- | ------ | ---------------- | ------- | ---------- |
| [nafnet_fp16.tflite](https://huggingface.co/litert-community/NAFNet-GoPro-width32-LiteRT) (deblur) | 38 MB | Float32 [1, 3, 256, 256] NCHW | Float32 [1, 3, 256, 256] (RGB [0,1]) | [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) | [MIT](https://github.com/megvii-research/NAFNet/blob/main/LICENSE) | [nafnet/](nafnet/) |
| [nafnet_sidd_width32_fp16.tflite](https://huggingface.co/litert-community/NAFNet-SIDD-width32-LiteRT) (denoise) | 62 MB | Float32 [1, 3, 256, 256] NCHW | Float32 [1, 3, 256, 256] (RGB [0,1]) | [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) | [MIT](https://github.com/megvii-research/NAFNet/blob/main/LICENSE) | [nafnet/](nafnet/) |

**Preprocessing**: RGB normalized to 0-1 (divide by 255), NCHW planar. Output is the restored RGB image in [0,1].

**Sample app**: [nafnet/](nafnet/) — image picker showing input | restored (GoPro deblur; the same app runs the SIDD **denoise** model via `scripts/build_sidd.py`, device-verified corr 0.999999).

# GPU Compatibility Notes

CompiledModel GPU requires **all ops** to be GPU-compatible. Key constraints:

- All tensors must be 4D or less
- No dynamic dimensions (-1) in reshape
- Avoid: TOPK_V2, GATHER, GATHER_ND, CAST (float-int), GELU, PACK, SPLIT
- ⚠ **Never collapse the batch dim of an attention / batched-matmul chain.** A rank-3 SDPA (`q/k/v` as `[heads, N, d]`) compiles, delegates every node, passes the op gate and matches the host exactly — yet ML Drift **silently returns wrong values** (SAM 2.1 mask decoder: corr **0.265** vs CPU on a Pixel 8a; still **0.473** with fp32 GPU compute forced, so it is a correctness bug, not an fp16 wall). Keep tensors at rank 4 (`[1, heads, N, d]`) — that also ran ~20% faster here. **Full GPU residency + a clean op gate + desktop parity do not imply correctness**; only a numeric GPU-vs-CPU check on device catches this.

**Proven conversion paths**:
1. **SavedModel → TFLiteConverter** — Eliminates PACK/SPLIT ops (used for YOLO11)
2. **Native Keras → from_keras_model()** — Full op control for ViT models
3. **litert-torch** — Only viable converter for Vision Transformers (ViT, TinyViT). onnx2tf breaks attention layers (corr≈0.3). See [docs/](docs/) for details.

**Common GPU-incompatible ops and fixes**:
- **GroupNorm** → Replace with manual 4D mean/var computation (`reshape(B*G, C//G, H, W)`)
- **Conv2d_WS** (weight standardization) → Pre-compute standardized weights, bake into regular Conv2d
- **F.normalize** → Manual `x / sqrt(sum(x*x) + eps)` to avoid div broadcast issues
- **GELU / QuickGELU** → `x * sigmoid(1.702 * x)` (SigmoidGELU approximation)
- **Swish / SiLU** → `x * sigmoid(x)`
- **`torch.bucketize`** → Pre-compute results for fixed input size, register as buffer
- **`padding='valid'` Conv2d** → Replace with `padding=0`
- **transformers `create_causal_mask`** → Monkey-patch with simple `torch.triu` mask for ONNX export
- **`scaled_dot_product_attention`** → Set `use_sdpa = False` to use manual matmul+softmax attention

> **Note**: litert-torch models use NCHW layout (PyTorch native). Large models (>150 MB) should be loaded from `filesDir` via `CompiledModel.create(path, options, null)` instead of APK assets.

# Snapdragon NPU (Hexagon)

The same `.tflite` files also run on the Qualcomm Hexagon NPU. **50 models** were measured
on a physical **Galaxy S26** (Snapdragon 8 Elite Gen 5 / SM8850, Hexagon v81) through
LiteRT `CompiledModel` — median of 50 runs after warmup, **one accelerator per process**,
and every row taken at thermal status `NONE`.

**The NPU is faster on 41 of the 50. It loads faster on 50 of 50 — no exceptions.**
Load ranges: NPU 96–676 ms against GPU 299–6199 ms.

| Model | NPU | GPU | GPU/NPU | NPU load | GPU load |
|---|---|---|---|---|---|
| `6drepnet` | **1.74 ms** | 8.18 ms | **4.69×** | **221 ms** | 749 ms |
| `sinet` | **3.08 ms** | 12.39 ms | **4.03×** | **155 ms** | 1314 ms |
| `plantnet__plantnet` | **0.89 ms** | 3.34 ms | **3.74×** | **117 ms** | 493 ms |
| `real_esrgan_x4v3` | **3.29 ms** | 12.30 ms | **3.74×** | **101 ms** | 299 ms |
| `faceparsing` | **7.01 ms** | 25.05 ms | **3.58×** | **123 ms** | 813 ms |
| `dewarp` | **4.99 ms** | 17.64 ms | **3.53×** | **199 ms** | 1243 ms |
| `dis` | **24.21 ms** | 72.43 ms | **2.99×** | **192 ms** | 1264 ms |
| `pidnet__pidnet_s` | **5.48 ms** | 16.20 ms | **2.95×** | **119 ms** | 1502 ms |

**Where the GPU wins**, it is not because the model fell off the NPU. All nine compile
**fully**, every operation on the NPU in a single partition — `zipformer_ctc_large` places
3637/3637, `memorize` 601/601 — and are still slower. Re-writing operations into
GPU-friendly equivalents has no lever here, because nothing is falling back:

| Model | NPU | GPU | GPU/NPU | NPU load | GPU load |
|---|---|---|---|---|---|
| `dinov2__dinov2_s_fp16` | 86.00 ms | **53.58 ms** | 0.62× | **285 ms** | 1096 ms |
| `zipformer_ctc_fp16` | 84.59 ms | **35.96 ms** | 0.43× | **440 ms** | 2489 ms |
| `zipformer_ctc_small_fp16` | 70.88 ms | **28.86 ms** | 0.41× | **355 ms** | 2045 ms |
| `zipformer_ctc_large_fp16` | 118.69 ms | **45.61 ms** | 0.38× | **615 ms** | 3071 ms |
| `edgetam-video__memorize` | 251.04 ms | **11.08 ms** | 0.04× | **140 ms** | 1336 ms |

The cause is not established; op count, dtype and architecture family are all unmeasured
here, so treat this as a result to check per model rather than a rule.

**fp16 needs no int8 quantization to reach the NPU.** Every model above compiles with all
operations placed on the NPU and nothing falling back.

## Two ways onto the NPU

**JIT — no per-SoC artifact, nothing extra to distribute.** LiteRT compiles the stock
`.tflite` on the device and caches the result. Measured on `ormbg`:

| | First load | Later loads | Inference |
|---|---|---|---|
| **JIT** (stock file) | 11,638 ms | **168 ms** | 24.8 ms |
| **AOT** (pre-compiled context) | **155 ms** | 155 ms | 25.6 ms |

After the first run the two are indistinguishable — **AOT buys only the first launch.**
Ship the ordinary `.tflite` and the runtime libraries inside your APK; no compile step,
no SoC-specific build, and new SoCs follow the runtime.

**AOT — fast on the very first launch too**, at the cost of one compiled artifact per SoC
(`SM8650`, `SM8750`, `SM8850`, … are byte-different) and a compile that ran from 9 s to
16 min per model in our sweep.

## Running on the NPU

Package these into `jniLibs/arm64-v8a/` and pass the directory to LiteRT. Pick the `vNN`
runtime from the device's Hexagon version: SM8550 → v73, SM8650 → v75, SM8750 → v79,
SM8850 → v81.

| File | From | JIT | AOT |
|---|---|---|---|
| `libLiteRtDispatch_Qualcomm.so` | `litert_npu_runtime_libraries.zip` — a **GitHub Release asset**, not in the Maven AAR | ✅ | ✅ |
| `libLiteRtCompilerPlugin_Qualcomm.so` | **`litert_npu_runtime_libraries_jit.zip`** — a *separate* release asset; it is **not** in the AOT zip | ✅ | — |
| `libQnnHtp.so`, `libQnnSystem.so`, `libQnnHtpV<NN>Stub.so`, `libQnnHtpV<NN>CalculatorStub.so` | QAIRT `lib/aarch64-android/` | ✅ | ✅ |
| `libQnnHtpPrepare.so` (82 MB — the on-device compiler) | QAIRT `lib/aarch64-android/` | ✅ | — |
| `libQnnIr.so`, `libQnnSaver.so` | QAIRT `lib/aarch64-android/` | ✅ | — |
| `libQnnHtpV<NN>Skel.so` | QAIRT `lib/hexagon-v<NN>/unsigned/` | ✅ | ✅ |

```kotlin
val env = Environment.create(
    context,
    mapOf(
        Environment.Option.DispatchLibraryDir to context.applicationInfo.nativeLibraryDir,
        // Required for JIT. Without it a stock model asked for on the NPU silently
        // lands on XNNPACK and returns a CPU-speed number with no error.
        Environment.Option.CompilerPluginLibraryDir to context.applicationInfo.nativeLibraryDir,
    ),
)
val options = CompiledModel.Options(Accelerator.NPU).apply {
    qualcommOptions = CompiledModel.QualcommOptions(
        htpPerformanceMode = CompiledModel.QualcommOptions.HtpPerformanceMode.BURST
    )
}
val model = CompiledModel.create(context.assets, "model.tflite", options, env)
```

⛔ **Every NPU failure in LiteRT is silent.** There is no CPU-fallback error; you get a
plausible number instead. Confirm from logcat that the graph actually went to the NPU:

```
Replacing 1 out of 1 node(s) with delegate (DispatchDelegate)   ← NPU
Replacing 246 out of 246 node(s) with delegate (TfLiteXNNPackDelegate)   ← CPU
```

Two traps that produce exactly that CPU line:

- **A missing dispatch or compiler-plugin directory is a warning, not an error.**
- **A missing dependency of the compiler plugin is reported one level down.** LiteRT
  summarises it as `Failed to apply compiler plugins: No compiler plugin found`; the real
  cause appears only as a `W`-level `dlopen failed: library "libQnnSaver.so" not found`.
  Read the `dlopen` line, not the summary.

Two build requirements: `useLegacyPackaging = true` in `packaging { jniLibs { … } }`,
or `nativeLibraryDir` points inside the APK and the DSP cannot open the skel; and Kotlin
**2.3+**, because LiteRT 2.2.0 ships Kotlin metadata 2.3.0.

## Compiling ahead of time (AOT)

AOT compilation is **Linux x86_64 only** — the macOS wheel ships no `apply_plugin_main`,
and the vendor SDK shims refuse to run. Docker `linux/amd64` works:

```bash
pip install ai-edge-litert==2.2.0 ai-edge-litert-sdk-qualcomm==2.2.0
```

```python
from ai_edge_litert.aot import aot_compile
from ai_edge_litert.aot.vendors.qualcomm import target as qc
aot_compile("model.tflite", output_dir="out",
            target=[qc.Target(soc_model=qc.SocModel.SM8850)], keep_going=True)
```

`CompilationResult.compilation_report()` prints `N / M ops offloaded to K partitions` —
the line that tells you whether anything fell back.

Three traps, all of which cost a build cycle:

- The SDK package downloads QAIRT at `pip install` time and **swallows a truncated
  download**, leaving a wheel with no `data/` directory. Verify it exists before compiling.
- A slim base image lacks `libc++1`, `libc++abi1` and `libatomic1`; the plugin `dlopen`
  reports them one at a time.
- `aot_compile()` does not forward arbitrary flags to the plugin. Call
  `apply_plugin_main` directly if you need one — but note the HTP performance mode is a
  runtime setting, not something the compile bakes in (the artifact is byte-identical).

The benchmark harness these figures came from is [`npubench/`](npubench/).

## Reading NPU benchmark numbers

On-device latency here moves with several things, so a figure without its conditions will
not reproduce:

- **Option state.** LiteRT's `Environment` is shared per process and the **first** model
  load fixes the dispatch options for every later one. A CPU model loaded first left the
  NPU without `BURST` and cost 6.2× on SSDLite. Measure one accelerator per process.
- **Execution order.** Pinning the NPU first fixed the NPU and made the GPU 29% slower —
  the confound moves to whatever you measure second.
- **Temperature.** Running alone is not running cold. `PowerManager.getThermalHeadroom()`
  (API 30+, no permission, ~1 Hz, `NaN` when called faster) is the value to watch;
  `THERMAL_STATUS` stayed `NONE` through a drift that cost 13.5%.
- **Screen recording.** `adb shell screenrecord` inflated GPU inference from 75 ms to
  192 ms on `ormbg` while leaving the NPU at 25 ms. Do not film a GPU-vs-NPU comparison.

# Text Embedding (RAG)

### Qwen3-Embedding-0.6B

[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (2025 SOTA, Apache-2.0)
re-authored to run **entirely on CompiledModel GPU** for on-device semantic search / RAG retrieval.
Last-token pooling = a **single forward** (no generation, no KV cache), so it is a plain `.tflite` —
not a `.litertlm`. Token embedding is done **host-side** (GATHER is GPU-banned), GQA heads are
`cat`-repeated (a broadcast matmul emits the Mali-rejected `BROADCAST_TO`), and a **max-normalized
RMSNorm** fixes the deep-stack fp16 overflow that otherwise collapses the 28-layer output to 0.

**On-device (Pixel 8a, Tensor G3 — verified):** all **3264/3264 nodes on the GPU delegate** (zero CPU
fallback), ~390 ms per embedding, output cosine **0.9997** vs the HF fp32 reference; semantic ranking
correct (*"What is the capital of China?"* → *"…Beijing"* 0.77, unrelated docs <0.1).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Qwen3-Embedding-0.6B | [HF: litert-community/Qwen3-Embedding-0.6B-LiteRT](https://huggingface.co/litert-community/Qwen3-Embedding-0.6B-LiteRT) | 881 MB FP16 + 310 MB embed table | inputs_embeds [1,128,1024] → hidden [1,128,1024] → 1024-d embedding | GPU |

**Sample app**: [text-embedding/](text-embedding/) — type a query → cosine-ranked documents. Also
upstreamed as [litert-samples #196](https://github.com/google-ai-edge/litert-samples/pull/196).

**Original project**: [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache-2.0)

### Qwen3-Reranker-0.6B

[Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (2025 SOTA, Apache-2.0)
re-authored to run **entirely on CompiledModel GPU** — the reranking half of on-device RAG
(embed → retrieve → **rerank**). It scores a `(query, document)` pair by `P("yes")` relevance in a
single forward pass. Same Qwen3-0.6B graph as the embedder; the only difference is a baked **2-logit
head** (tied-embedding rows for `"no"`=2152 / `"yes"`=9693) → `[1,256,2]`, host softmax → P(yes).

**On-device (Pixel 8a, Tensor G3 — verified):** all nodes on the GPU delegate, `P(yes)` parity
**ref 0.9995 / dev 0.9994**; query *"capital of China?"* → Beijing doc **0.999**, all others **0.000**.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Qwen3-Reranker-0.6B | [HF: litert-community/Qwen3-Reranker-0.6B-LiteRT](https://huggingface.co/litert-community/Qwen3-Reranker-0.6B-LiteRT) | 882 MB FP16 + 310 MB embed table | inputs_embeds [1,256,1024] → logits [1,256,2] → P(yes) | GPU |

**Sample app**: [text-reranking/](text-reranking/) — query + candidate docs → P(yes) ranking. Also
upstreamed as [litert-samples #197](https://github.com/google-ai-edge/litert-samples/pull/197).

**Original project**: [Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (Apache-2.0)

### GLiNER2.5 Small (schema-based entity extraction)

[fastino/gliner2.5-small-v1](https://huggingface.co/fastino/gliner2.5-small-v1) (74M, Apache-2.0, DeBERTa-v3-xsmall
**BoundaryExtractor**) converted to LiteRT as a **dense prefix + host sparse decoder**: the graph runs the encoder,
the boundary encoder/query head and every per-token projection, and stops at the first data-dependent op (top-k /
`unique`); the host does the word-embedding lookup before it and the upstream candidate pooling / pair scoring /
span decoding after it (16 tensors, 466 KB, `gliner2` functions). One packed rank-4 output, attention at rank 4,
DeBERTa log-bucket relative positions and the 128-word boundary window baked as constants (needed beyond N=128).

**On-device (Galaxy S26, SM8850, LiteRT 2.2.0 — verified):** fully on the GPU delegate (one partition) with
`GpuOptions(precision = FP32)` (default precision → NaN); **span micro-F1 1.000 vs the official fp32 gliner2
implementation on 70 inputs** at every window; GPU median 12.5 / 27.5 / 121 ms (windows 128 / 256 / 512, fp16
weights). Dynamic-range int8 does not compile on ML Drift (catalog D13); fp16 weight storage is the compact variant.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| GLiNER2.5 Small s128 / s256 / s512 | [HF: litert-community/GLiNER2.5-Small-LiteRT](https://huggingface.co/litert-community/GLiNER2.5-Small-LiteRT) | 54 / 64 / 84 MB fp16-weight (98 / 108 / 128 MB fp32) + 197 MB embed table | inputs_embeds [1,N,384] + mask + routing → packed [1,1,1,1108·T+4574] (17 logical outputs) → host sparse decode → spans | GPU |

**Sample app**: [gliner25/](gliner25/) — Kotlin host (word splitter + SentencePiece Unigram tokenizer, memory-mapped embedding lookup, float32 port of the upstream sparse decoder) in a Compose app: type text → highlighted entities with confidence and offsets, GPU / CPU selectable. On the Galaxy S26 (LiteRT 2.2.0, GPU FP32 precision, debug build) the app returns the official fp32 spans on 70/70 validation texts; at s128 the graph takes ~12 ms to readback and the Kotlin host decode ~10 ms (s512: ~92 ms / ~13 ms). The same module is mirrored in the HF repo under `android/`.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-09-19 GLiNER2.5 section).

**Original project**: [fastino-ai/GLiNER2](https://github.com/fastino-ai/GLiNER2) (Apache-2.0)

### GLiNER2.5 Multi (multilingual schema-based entity extraction, English + Japanese verified)

[fastino/gliner2.5-multi-v1](https://huggingface.co/fastino/gliner2.5-multi-v1) (Apache-2.0, mDeBERTa-v3-base
**BoundaryExtractor**, hidden 768, vocabulary 250,112) converted with the GLiNER2.5 Small recipe above (dense prefix +
host sparse decoder, one packed rank-4 output, baked log-bucket relative positions) plus two fp32-exact rewrites that
keep the same files finite under fp16 delegates: attention-mask fill −10000 and every LayerNorm computed on x·2⁻³ with
eps·2⁻⁶ (bit-identical to the stock graph, 60/60 comparisons). The host looks up a **float16 embedding table (384 MB,
upcast per row; fp32 768 MB reference)** and chooses the official word splitter per request (`whitespace` for
space-delimited text, `char` for Japanese / CJK — `。` costs one extra slot).

**On-device (Galaxy S26, SM8850, LiteRT 2.2.0 — verified):** GPU with `GpuOptions(precision = FP32)` returns the official
fp32 gliner2 spans on every bilingual input (70 / 75 / 80 inputs, 35 English + 45 Japanese; span F1 1.000, confidence
drift ≤ 1.4e-3) at windows 128 / 256 / 512, one partition; median 24.3 / 93.0 / 422.5 ms sustained (24.5 / 63.5 / 200.9 ms
on a cool phone — the s256 / s512 jobs throttle). GPU default precision stays finite but flips one threshold near-tie
(69/70, drift 0.033). **Hexagon NPU (JIT, one DispatchDelegate node, all three windows compile):** 69/70, 72/75, 77/80 —
every difference a 0.5-threshold near-tie (official 0.502 / 0.503, NPU 0.519) — at 8.3 / 34.4 / 186.5 ms; reported on the
card, not offered as a validated path. CPU (XNNPACK): all spans identical.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| GLiNER2.5 Multi s128 / s256 / s512 | [HF: litert-community/GLiNER2.5-Multi-LiteRT](https://huggingface.co/litert-community/GLiNER2.5-Multi-LiteRT) | 192 / 211 / 250 MB fp16-weight (364 / 383 / 422 MB fp32) + 384 MB fp16 embed table (768 MB fp32) | inputs_embeds [1,N,768] + mask + routing → packed [1,1,1,1492·T+6494] (17 logical outputs) → host sparse decode → spans | GPU (NPU measured) |

**Sample app**: [gliner25/](gliner25/) — a model picker next to Small: Multi files go to `files/multi/`
(`scripts/install_to_device.sh --multi`), the same Kotlin Unigram tokenizer reads the mDeBERTa `tokenizer.json`, the
`char` splitter serves Japanese next to `whitespace`, and the float16 table's selected rows are upcast to float32. On
the Galaxy S26 (LiteRT 2.2.0, debug build, 2026-10-18) the debug gate returns the official spans for both worked
sentences on GPU FP32 and CPU (max confidence difference 4.4e-5); s128 graph medians are 23.4–24.8 ms on GPU and
35.1–35.5 ms on CPU, and in the app the Japanese sentence came back with graph 24.11 ms (tokenize + embed 10.55 ms,
decode 11.69 ms).
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-10-02 GLiNER2.5 Multi section).

**Original project**: [fastino-ai/GLiNER2](https://github.com/fastino-ai/GLiNER2) (Apache-2.0); encoder
[microsoft/mdeberta-v3-base](https://huggingface.co/microsoft/mdeberta-v3-base) (MIT)

### GLiFormer Large v1 — NER path (schema-prompted entity extraction, 575M)

[knowledgator/gliformer-large-v1](https://huggingface.co/knowledgator/gliformer-large-v1) (575.6M, Apache-2.0, layout-aware
DeBERTa-large backbone, 24 layers / hidden 1024; one encoder shared by NER, classification, relations and structuring) —
only the **NER path** is converted: encoder (text inputs only; the layout/page embeddings are skipped exactly as the upstream
text path does) → first-subtoken pooling → the checkpoint's one-layer BiLSTM over words → parent-anchor linear fusion with the
five `[ENTITY]` label embeddings → AnchoredSpanScorer → start/end/inside logits `[1,T,5,3]`. The host does the token-table
lookup before the graph (128,008 × 1024 rows, fp32 or fp16 file) and runs the unchanged upstream start/end/inside pairing decoder
after it. Attention at rank 4, float masks, one-hot routing as matmul, exact DeBERTa log-bucket relative positions as O(N)
projected tables, one packed rank-4 output.

**On-device (Galaxy S26, SM8850, LiteRT 2.2.0 — verified):** the 128-token window runs as one graph fully on the GPU delegate
(4149/4149 ops, one partition, `GpuOptions(precision = FP32)` — the default precision returns finite logits but zero entities),
82 ms median, 10/10 exact spans. **The 256/512-token windows do not compile as one GPU graph**: the unrolled BiLSTM head
(≥ 6,286 ops) crashes the ML Drift compiler (SIGSEGV, not memory — it dies at 570 MB RSS with the recurrent weights supplied
as runtime inputs), while the encoder alone (1,773 ops) compiles at every window. They ship as **encoder on GPU + head on CPU**
behind one host API that picks the window: s256 15/15 exact at 410 ms in one process (4.6 GB resident), s512 20/20 at
≈ 1.3 s (head 4.7 GB resident — s256 is the practical upper window on a phone). Span micro-F1 1.000 vs the official fp32
`gliformer` implementation on 70 inputs (fp32 and fp16-weight files). Memory is the cost of this model: s128 loads 2.6 GB
resident and peaks at 4.5 GB during compile; first call after process start 5.0 s (80 ms thereafter). Flagship phones only.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| GLiFormer Large v1 NER s128 | [HF: litert-community/GLiFormer-Large-NER-LiteRT](https://huggingface.co/litert-community/GLiFormer-Large-NER-LiteRT) | 707 MB fp16-weight (1.36 GB fp32) + 262 MB fp16 table (524 MB fp32) | inputs_embeds [1,128,1024] + mask + routing (text / parent / 5 labels) → packed [1,1,48,15] start/end/inside logits → host pairing decoder → spans | GPU |
| GLiFormer Large v1 NER s256 / s512 (split) | same repo | encoder 707 / 807 MB + head 53 / 56 MB (fp16-weight) | encoder: inputs_embeds [1,N,1024] + mask → hidden [1,1,N,1024]; head: hidden + routing → logits [1,1,N,15] | encoder GPU + head CPU |

Python host runtime (`host_assets/runtime`, one `extract(text, labels)` call, window and backend chosen automatically) ships in the
HF repo.

**Sample app**: [gliformer/](gliformer/) — Kotlin host (whitespace word splitter, SentencePiece Unigram tokenizer, memory-mapped fp16
table lookup with upcast, routing construction, float32 port of the upstream start/end/inside pairing decoder) in a Compose/MVVM app:
type text → highlighted entities with score and offsets; GPU / CPU selectable; s128 as one graph, s256 as encoder (GPU) + head (CPU),
one window resident at a time; the whole pipeline is warmed 12 times before Ready. On the Galaxy S26 (LiteRT 2.2.0, GPU FP32 precision)
the app returns the official fp32 spans on 60/60 (s128 GPU), 60/60 (s128 CPU) and 65/65 (s256 split) validation inputs, with the on-device
tokenizer output identical to the captured Python inputs on all 80; graph readback medians 116 / 189 / 526 ms; process RSS 2.4 GB (s128)
and 4.4 GB (s256 pair). Non-debuggable build: launch → Ready 4.8 s, first Extract tap 168 ms, fifth 155 ms (screen on). The same module
is mirrored in the HF repo under `android/`.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-09-26 GLiFormer section).

**Original project**: [Knowledgator/GLiFormer](https://github.com/Knowledgator/GLiFormer) (Apache-2.0)

### Laya Multilingual (typed text decisions)

[convaiinnovations/laya](https://huggingface.co/convaiinnovations/laya) multilingual checkpoint (322M, Apache-2.0, **mmBERT-base** encoder + a typed decision head): give it a text or JSON state plus questions defined at request time — pick one of N options, score on an ordinal scale, or a yes/no probability — and every option is scored at its own `<mask>` marker in one forward pass per question. Converted as **one question row per call**: the graph runs the encoder, the two head layers and the option scorer at every position; the host builds the prompt, does the token-embedding lookup from a memory-mapped float16 table, reads the logits at the marker positions and applies a per-bucket temperature. A 1 MB second graph holds the act head.

**On-device (Galaxy S26, LiteRT 2.2.0 — verified):** fully on the GPU delegate (1779/1779 ops, one partition) with `GpuOptions(precision = FP32)`; on 201 English/Japanese question rows the answers match the official fp32 `laya` 0.3.4 implementation (same argmax on 81/81 choice and score questions, max probability difference 0.0014 with fp16 weights); **GPU median 51 ms per question at 256 tokens** (CPU 163 ms), 60 ms end to end in the sample app. **On the Hexagon NPU (JIT) the same file runs at 36 ms per question** with the same answers (81/81, max probability difference 0.0069; the whole graph in one `DispatchDelegate` node; about 40 s to compile on the first launch, 0.2 s afterwards). The NPU computes in fp16, so the graph carries three rewrites that are exact in fp32 — a power-of-two pre-scale in each large LayerNorm, −1e4 attention masks instead of −1e9, and a power of two moved between the GeGLU gate and the output projection in layers 11–12; without them every row is non-finite on the NPU and on the GPU at FP16. GPU fp16 arithmetic stays off: with FP32 accumulation one row misses the 0.01 limit, plain FP16 changes one of 81 answers. With the token table inside the graph, the fp16-weight file does not compile on ML Drift (the EMBEDDING_LOOKUP fed by a DEQUANTIZE is rejected: `Empty quantization params`); the fp32 in-graph table compiles (1.29 GB, ~7 s, the form shipped in [litert-community/laya-LiteRT](https://huggingface.co/litert-community/laya-LiteRT)), and fp16 FULLY_CONNECTED weights with DEQUANTIZE compile fully.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Laya Multilingual s256 / s512 | [HF: litert-community/Laya-Multilingual-LiteRT](https://huggingface.co/litert-community/Laya-Multilingual-LiteRT) | 251 / 252 MB fp16-weight (501 / 502 MB fp32) + 393 MB fp16 token table + 0.8 MB act head | inputs_embeds [1,N,768] + attention_mask [1,N] + qtype_onehot [1,3] → token_logits [1,N] + pooled_cls [1,768] → host marker gather + softmax; act head [1,768]+[1,4] → [1,2] | GPU + NPU (s256 verified; s512 desktop CPU only) |
| Laya English s256 / s512, typed-decisions s256 / s512 | [HF: litert-community/Laya-English-LiteRT](https://huggingface.co/litert-community/Laya-English-LiteRT) | 740 / 741 MB fp16-weight (1,478 / 1,480 MB fp32) per checkpoint + 103 MB fp16 token table + 1.1 MB act head | inputs_embeds [1,N,1024] + attention_mask [1,N] + qtype_onehot [1,3] → token_logits [1,N] + pooled_cls [1,1024] → host marker gather + softmax; act head [1,1024]+[1,4] → [1,2] | GPU + NPU (s256 and s512 verified, both checkpoints) |

**English and typed-decisions checkpoints (ModernBERT-large, 421M):** the same graph cut, shipped as [litert-community/Laya-English-LiteRT](https://huggingface.co/litert-community/Laya-English-LiteRT) (root = English, `typed-decisions/` = the fine-tune, each with its own fp16 token table `[50368,1024]`, act head, tokenizer pair and config). On the Galaxy S26 (LiteRT 2.2.0, GPU FP32) every graph compiles as one partition (2223/2223 ops with fp16 FC weights, 2100/2100 fp32); on 140 English + 100 typed-decisions rows at 256 tokens and 209 + 175 at 512 the answers match the official fp32 implementation (same argmax on every choice/score question, max probability difference 0.0008 with fp16 weights, 6e-5 fp32); **GPU median 123 ms per question at 256 tokens (English), 126 ms (typed-decisions)**; the 512-token graphs measured 616–623 ms on an already warm phone (40–44 °C). **On the Hexagon NPU** (2026-09-29, the same fp16-safe rewrites; residual values reach 3.3e4 from layer 20): **66 ms per question at 256 tokens (English) and 73 ms (typed-decisions)**, 167 / 174 ms at 512, the same argmax on every choice/score question, max probability difference 0.0072; the token-id form in laya-LiteRT also runs there (English fp32 84 ms, 0.0054; multilingual fp16-weight 37 ms, 0.0068). The ModernBERT ByteLevel BPE tokenizer is not ported to Kotlin: the card's Kotlin block covers the table lookup and the graph call, and the Python host covers the whole pipeline.

**Sample app**: [laya/](laya/) — pure-Kotlin host (Gemma-style BPE tokenizer with Metaspace and byte fallback, the upstream prompt builder, memory-mapped embedding lookup, decoder and calibration) in a Compose app: pick Email triage / Support intent / Moderation, edit the Japanese or English text, and read per-question answers with probabilities. The on-device tokenizer output matched the Python reference on 201/201 rows. The HF repo also carries a standalone Python host (`laya_host.py`, no torch), the host contract, temperatures fitted per question type and option count on licensed EN/JA data, and the same module under `android/`.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-09-22 Laya section; 2026-09-29 fp16 / NPU section).

**Original project**: [NandhaKishorM/laya](https://github.com/NandhaKishorM/laya) (Apache-2.0)

### Julia-1 (typed decisions)

[SupersonicLabs/Julia-1](https://huggingface.co/SupersonicLabs/Julia-1) (144.3M, Apache-2.0, **mmBERT-small** encoder + a decision head) reads a state (text or JSON), a typed question and 2–20 options, and returns one probability per option from one forward pass: `choice` picks an option, `score` gives the expected index on an ordered rubric, `noul` gives P(true). Same graph cut as Laya (one question row per call; the host tokenizes, looks the ids up in a float16 table, reads the logits at the `<mask>` markers and applies softmax), but the options are the criteria descriptions themselves (no `level i:` / `false:` prefixes), there is no calibration (T=1) and no act head. The checkpoint's weights are float32, so the shipped float16 token table moves probabilities by up to 0.0077 and every fp16 arithmetic path changes answers: **GPU FP32 only** (Galaxy S26 NPU: 684/706 rows, max Δp 0.425 — not shipped).

**On-device (Galaxy S26, LiteRT 2.2.0 — verified 2026-09-30):** fully on the GPU delegate (1,704/1,704 ops, one partition) with `GpuOptions(precision = FP32)`; on 706 rows (all 306 boundary rows plus 400 others) the answers match the author's runtime on every row (argmax 706/706, max probability difference 0.0077 with the float16 table, 0.00005 with a float32 table); **GPU median 81.5 ms per question at 512 tokens** (warm rows 56.8–103.0 ms, thermal status 0 before and after, battery 32.6 → 37.8 °C), 298.5 ms at 1,024 tokens (100 rows, thermal status 2). On desktop CPU the S1024 graph gives the author's answer on all 2,000 typed-decisions test questions (426/600 choice, 542/800 score, 483/600 noul, the author's CPU FP32 numbers).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Julia-1 s512 / s1024 | [HF: litert-community/Julia-1-LiteRT](https://huggingface.co/litert-community/Julia-1-LiteRT) | 185 / 189 MB fp32 graph + 197 MB fp16 token table + 34 MB tokenizer.json | inputs_embeds [1,N,384] + attention_mask [1,N] + qtype_onehot [1,3] → token_logits [1,N] → host marker gather + softmax | GPU FP32 (s512 verified on 706 rows, s1024 on 100) |

**Sample app**: [julia1/](julia1/) — pure-Kotlin host (the Laya sample's Gemma-style BPE tokenizer, which is the same `tokenizer.json`, the author's strict sequence rules with no truncation, memory-mapped float16 lookup, float64 softmax decoder) in a Compose app: pick Support ticket / Agent trace / Product review, edit the text, and read per-question answers with probabilities. On the S26 the on-device tokenizer and builder reproduced the reference host's ids and markers on 2,065/2,065 requests that fit 512 tokens and rejected the 35 longer ones; the debug gate's 706 rows gave the numbers above. The HF repo carries the standalone Python host (`julia_litert.py`, no torch) and the conversion scripts.

Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-09-30 Julia-1 section).

**Original project**: [SupersonicLabs/Julia-1](https://huggingface.co/SupersonicLabs/Julia-1) (Apache-2.0)

### Phocinae-Largha-150M (typed decisions)

[Phocinae/Phocinae-Largha-150M-v1](https://huggingface.co/Phocinae/Phocinae-Largha-150M-v1) (v1.1, 144.3M, Apache-2.0, the Phocinae project: **mmBERT-small** encoder + the laya decision head) reads a state (text or JSON) and typed questions and returns calibrated answers from one forward pass per question: `choice` picks one of your options, `score` picks a level on your rubric, `noul` gives P(true); an act head gives the publisher's escalation probability. The author's words: "Tiny model. Big decisions." — not a chat model, no generated text, robust to option reordering. Same graph cut as Laya (one question row per call, `CLS <type> question: … SEP [MASK] option … SEP state SEP`, head budget 192 tokens; the host tokenizes, looks the ids up in a float16 table, reads the logits at the `[MASK]` markers and applies the publisher's temperatures). The LayerNorms of encoder layers 12–21 and the final norm are computed on their input scaled by 2⁻⁶ (exact in fp32), which is what lets the fp16 paths (GPU FP16, NPU) pass the bar.

**On-device (Galaxy S26, LiteRT 2.2.0 — verified 2026-10-11 with this sample's debug check):** NPU (Qualcomm Hexagon, LiteRT JIT, the whole graph in one partition): 1,552/1,552 non-near-tie public test decisions identical to the publisher's fp32 PyTorch runtime (43/45 near ties), max probability difference 0.0032, **19.8 ms per question at 384 tokens** (warm median, write + run + readback, 1,597-row run); GPU FP16: 1,552/1,552 (42/45), max 0.0158, 22.9 ms; GPU FP32: 1,552/1,552 (45/45), max 0.0008, 68.8 ms in the heated run (minimum 40.8). On rested timed runs (one question's row, median of 20 after 5 warm-ups) the NPU runs 16.8 / 19.7 / 26.9 ms at 256 / 384 / 512 tokens and GPU FP16 15.3 / 22.4 / 30.7 ms; the model card holds every row.

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| Phocinae-Largha-150M L256 / L384 / L512 | [HF: litert-community/Phocinae-Largha-150M-LiteRT](https://huggingface.co/litert-community/Phocinae-Largha-150M-LiteRT) | 92.7 / 93.4 / 94.4 MB fp16-weight graph (`inputs_embeds`) + 196.6 MB fp16 token table + 34 MB tokenizer.json + 0.4 MB act head; also an int8-table form with `input_ids` (one file per window) | inputs_embeds [1,L,384] + attention_mask [1,L] + qtype_onehot [1,3] → token_logits [1,L] + pooled_cls [1,384] → host marker gather + temperature softmax; act head (pooled_cls, feats) → act_logits | NPU (L384 / L512 ship), GPU FP16 (L256 ship), GPU FP32, CPU |

**Sample app**: [phocinae/](phocinae/) — a fork of the Laya sample (pure-Kotlin BPE tokenizer, the laya prompt builder, memory-mapped float16 lookup, float64 softmax decoder with the publisher's temperatures) with an editor: type or paste a situation, pick one of four question sets (deploy run, support ticket, invoice, security alert; the questions live in `presets.json`), choose GPU FP32 / GPU FP16 / NPU / CPU and tap **Decide**; each question gets one big answer with its probability and the other options' probabilities in a line. The debug gate (`--ez gate true`) replays the 1,597 public test decisions of the 384-token window through the app's own tokenizer, builder and graphs and writes a report; the numbers above are its. The HF repo carries the standalone Python host (`host/phocinae_litert.py`, no torch), the conversion scripts and the card with every measured row.

Recipe notes: the model card's conversion section (the hf-to-litertlm mirror holds the scripts).

**Original project**: [Phocinae/Phocinae-Largha-150M-v1](https://huggingface.co/Phocinae/Phocinae-Largha-150M-v1) (Apache-2.0)


### Open Decision (DeBERTa-v3-large, typed decisions)

[com-kotobalabs/open-jev-deberta-v3-large](https://huggingface.co/com-kotobalabs/open-jev-deberta-v3-large) (434M, Apache-2.0, English, **DeBERTa-v3-large** encoder + a span-pool decision head): give it a text (the state) plus questions defined at request time — `choice` over 2–255 options, `score` over 2–10 ordered levels, `noul` yes/no — and every question is answered from one forward pass with a calibrated probability distribution. Converted in the host-lookup form: `inputs_embeds [1,S,1024]` + `attention_mask [1,S]` + two routing inputs `[1,128,S]` (the question-text and option-text means of the author's span pooling as matrix products) → `logits [1,1,1,128]`; the host tokenizes, looks the rows up in a memory-mapped float16 table, builds the routings and applies softmax at temperature 1.05 within each question.

**On-device (Galaxy S26, LiteRT 2.2.0 — verified):** fully on the GPU delegate (1785/1785 ops, one partition) with `GpuOptions(precision = FP32)`; on 500 requests / 1,302 questions of the author's public test files (754 boundary questions) every question gets the same winning option as the author's implementation on CPU FP32 (max probability difference 0.00083); **GPU median 697 ms per 512-token request** [576, 1202] over a 6-minute run that warmed the phone from thermal status 0 to 3. At S256 the GPU FP32 median is 408 ms (419 requests, 1,074/1,074 answers). Default GPU precision returns non-finite outputs (the attention mask constant −3.4e38 is −inf in fp16); with a −1e4 mask and a power-of-two LayerNorm pre-scale (both exact in fp32) Mac Metal fp16 keeps every answer and **the Hexagon NPU keeps 274 of 276 answers at 110 ms per 256-token request**, two near-tie questions short of the strict bar, so the shipped files stay GPU-FP32-only. The NPU JIT prepare of the S512 graph aborts out of memory on the S26 (`libQnnHtpPrepare` sequencing stage). On desktop CPU all 4,327 questions of the 1,809 fixture requests match (fp16 weights + fp16 table, max probability difference 0.0016).

| Model | File | Size | Input → Output | Delegate |
|---|---|---|---|---|
| Open Decision s256 / s512 | [HF: litert-community/Open-Decision-DeBERTa-v3-Large-LiteRT](https://huggingface.co/litert-community/Open-Decision-DeBERTa-v3-Large-LiteRT) | 713 / 813 MB fp16-weight + 262 MB fp16 word table + 8.7 MB tokenizer.json | inputs_embeds [1,N,1024] + attention_mask [1,N] + q_routing [1,128,N] + o_routing [1,128,N] → logits [1,1,1,128] → host softmax (T 1.05) per question | GPU FP32 (s512 verified on the S26; s256 desktop + Metal) |

**Sample app**: [opendecision/](opendecision/) — pure-Kotlin host (the DeBERTa-v3 Unigram tokenizer with SentencePiece's precompiled charsmap ported as Hugging Face tokenizers reads it, the author's sequence rules with no truncation, memory-mapped float16 lookup, routing builder, read-out at T 1.05) in a Compose app: pick a support ticket / review sentence / passage preset, edit the state and the questions, and read every answer with its probabilities. The Kotlin tokenizer and builder reproduce the official ids and spans on 1,809/1,809 fixture requests on the JVM. The HF repo carries the standalone Python host (`decision_litert.py`, no torch), the host contract, the Kotlin block and the conversion scripts.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-10-01 Open Decision section).

**Original project**: [kotoba-lang/typed-decisions](https://github.com/kotoba-lang/typed-decisions) (Apache-2.0); base model [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large) (MIT)
### ModernBERT-Ja-310M Decision (Japanese cross-encoder, typed decisions)

[argos1111/modernbert-ja-310m-jev](https://huggingface.co/argos1111/modernbert-ja-310m-jev) (315M, CC BY-SA 4.0, Japanese; `ModernBertForSequenceClassification` fine-tuned from [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m), MIT): a cross-encoder that reads one `<s> 質問: …\n状況: … </s><s> candidate </s>` pair and returns one logit; the softmax over a question's candidates gives `choice` / `score` / true-false probabilities, so a request costs one graph call per candidate. Converted in the host-lookup form: `inputs_embeds [1,S,768]` + `attention_mask [1,S]` → `logit [1,1,1,1]` (S256 / S512, float16 weights, 157 MB float16 token table); the host renders the texts as the author's serving code does, tokenizes each pair with `tokenizer.json` (`truncation="only_first"`, 512), pads with id 3 and applies the softmax.

**On-device (Galaxy S26, LiteRT 2.2.0 — verified):** fully on the GPU delegate (1911/1911 ops, one partition) with `GpuOptions(precision = FP32)`; on 547 requests / 621 questions (JGLUE v1.3 test subset 250 JNLI + 250 JCommonsenseQA, the author's 16 items and 12-question example, 30 invented Japanese requests; 123 boundary questions) every question gets the same winning candidate as the reference (the card's transformers snippet, 5.17.0, CPU FP32), max probability difference 0.00079; **GPU median 416 ms per 512-token pair** [184, 669] over a 17-minute run that warmed the phone from thermal status 0 to 2, 229 ms per 256-token pair on the hot phone. **The Hexagon NPU compiles both windows whole (one DispatchDelegate node, JIT 30 s / 83 s) and keeps every winning candidate: 42 ms per 256-token pair and 143 ms per 512-token pair**, but one of the 621 questions moves by 0.0113 (bar 0.01; the same with a float32 table, so it is the HTP's fp16 arithmetic), so the card lists the NPU with that number and the GPU with explicit FP32 as the verified path. The shipped graphs carry the Laya fp32-exact rewrites (−1e4 masks, SafeLayerNorm 2⁻ᵏ with k 5–6 in layers 14–24 where the residual reaches 2,694): with them fp16 computation is finite everywhere but still moves answers (Mac Metal default precision 619/621, S26 GPU default precision 2 of 60 questions over 0.01). On desktop CPU and Metal explicit FP32 all 621 questions match (fp16 weights + fp16 table, 0.00079).

| Model | File | Size | Input → Output | Delegate |
|---|---|---|---|---|
| ModernBERT-Ja-310M Decision s256 / s512 | [HF: mlboydaisuke/ModernBERT-Ja-310M-Decision-LiteRT](https://huggingface.co/mlboydaisuke/ModernBERT-Ja-310M-Decision-LiteRT) | 474 / 475 MB fp16-weight + 157 MB fp16 token table + 6.7 MB tokenizer.json | inputs_embeds [1,N,768] + attention_mask [1,N] → logit [1,1,1,1], one call per candidate → host softmax per question | GPU FP32 (both windows verified on the S26); NPU runs both windows, one question over the 0.01 bar |

**Sample app**: none yet. The HF repo carries the standalone Python host (`decision_litert.py`, tokenizers + numpy + ai-edge-litert), the host contract, the compiled Kotlin block, the debug gate app that produced the S26 rows (`android/gate/`), the conversion scripts and the card. A Compose sample needs a pure-Kotlin port of the Unigram tokenizer (Metaspace, byte fallback, pair template) and is a separate step.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-10-02 ModernBERT-Ja Decision section).

**Original project**: the author's serving code (GitHub Argos1111/jev_local); base model [sbintuitions/modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m) (MIT); training data JGLUE / JCoLA (CC BY-SA 4.0), JCommonsenseMorality (MIT), MASSIVE (CC BY 4.0) per the author
### GLiNER2.5-Decide (zero-shot text classification)

[fastino/GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide) (DeBERTa-v3-large, Apache-2.0,
gliner2 **span** architecture, classification path only) converted to LiteRT as **encoder + classification
head**: the graph takes the word-embedding rows, the attention mask and a one-hot routing matrix of the `[L]`
label markers, and returns one logit per label slot (32). The host builds the gliner2 schema and tokens and
looks up the embeddings before it, and applies softmax / sigmoid and the threshold after it. The graph body is
the GLiNER2.5 Small shaped-DeBERTa type unchanged (rank-4 attention, exact log-bucket relative positions baked
as constants), here 24 layers at hidden 1024.

**On-device (Galaxy S26, SM8850, LiteRT 2.2.0 — verified):** fully on the GPU delegate (1,780/1,780 nodes, one
partition) with `GpuOptions(precision = FP32)` (default precision: 14/42 decisions correct); decisions equal
the official fp32 gliner2 result on **126/126** (request, window) pairs in the sample app on GPU FP32 and on
CPU, and on 361/361 requests on desktop LiteRT CPU. GPU median 69.6 / 198.8 / 733.1 ms back to back from a
cool start (windows 128 / 256 / 512, fp16 weights; opening request 66.3 / 174.9 / 575.2 ms before the GPU
clock steps down).

| Model | Download | Size | Input → Output | Placement |
| ----- | -------- | ---- | -------------- | --------- |
| GLiNER2.5-Decide s128 / s256 / s512 | [HF: litert-community/GLiNER2.5-Decide-LiteRT](https://huggingface.co/litert-community/GLiNER2.5-Decide-LiteRT) | 660 / 711 / 811 MB fp16-weight (1.27 / 1.32 / 1.42 GB fp32) + 262 MB fp16 embed table | inputs_embeds [1,N,1024] + attention_mask [1,N] + label_routing [1,32,N] → logits [1,1,1,32] → host softmax / sigmoid → decisions | GPU |

**Sample app**: [gliner25decide/](gliner25decide/) — Kotlin host (word splitter + SentencePiece Unigram tokenizer, gliner2 schema tokens, memory-mapped float16 embedding table with float32 upcast, decision rules) in a Compose app: text + one task per line → decision and probability per task, GPU / CPU selectable. On the Galaxy S26 (LiteRT 2.2.0, GPU FP32, debug build) a request right after a cold start takes 72–78 ms end to end at s128 (after 0.38–0.39 s of warm-up) and requests paced every 2 s a median 93.0 ms. The same module is mirrored in the HF repo under `android/`.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-09-26 GLiNER2.5-Decide section).

**Original project**: [fastino-ai/GLiNER2](https://github.com/fastino-ai/GLiNER2) (Apache-2.0)

### GLiClass-Edge v3.0 (zero-shot text classification)

[knowledgator/gliclass-edge-v3.0](https://huggingface.co/knowledgator/gliclass-edge-v3.0) (32.7M, Apache-2.0, English,
GLiClass uni-encoder on the ModernBERT encoder jhu-clsp/ettin-encoder-32m): the labels and the text go into one
sequence (`<<LABEL>>label 1<<LABEL>>label 2…<<SEP>>` + optional prompt + text), and one forward pass scores every
label, up to 25. Single-label takes the softmax top label; multi-label returns every label with sigmoid ≥ 0.5.
Converted in the host-lookup form: `inputs_embeds [1,S,384]` + `attention_mask [1,S]` + a one-hot
`label_routing [1,25,S]` of the `<<LABEL>>` tokens → `logits [1,1,1,25]`. The host tokenizes (byte-level BPE),
looks the rows up in a memory-mapped float16 table, and applies softmax / sigmoid and the threshold.

**On-device (Galaxy S26, LiteRT 2.2.0, verified):** fully on the GPU delegate (670/670 nodes, one partition per
window) with `GpuOptions(precision = FP32)`. In the sample app the single-label and multi-label answers equal the
official `gliclass` 0.1.20 pipeline (CPU fp32) on **552/552** requests from text to labels (482 at s128, 70 at
s256), on GPU FP32 and on CPU; **GPU graph median 5.86 ms at s128 and 8.23 ms at s256** (input write to readback).
Default GPU precision runs but changes answers: LayerNorm row sums reach 6.4e6, above the fp16 maximum. The shipped
graphs carry a power-of-two LayerNorm pre-scale (exact in fp32); with it the default-precision GPU keeps 475/482
top labels and 455/482 label sets at 3.86 ms, and **the Hexagon NPU runs the whole graph in one partition at
2.51 ms** with 480/482 and 462/482, so the shipped mode stays GPU FP32. On desktop CPU all 552 requests match
(fp16 table, max |Δlogit| 0.009); the fp16-weight graphs change 2 near-tie answers.

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| GLiClass-Edge s128 / s256 | [HF: litert-community/GLiClass-Edge-v3.0-LiteRT](https://huggingface.co/litert-community/GLiClass-Edge-v3.0-LiteRT) | 54 / 54 MB fp32 (27 / 27 MB fp16-weight) + 39 MB fp16 embed table + 3.6 MB tokenizer.json | inputs_embeds [1,N,384] + attention_mask [1,N] + label_routing [1,25,N] → logits [1,1,1,25] → host softmax / sigmoid | GPU FP32 (verified on the S26; CPU also verified) |

**Sample app**: [gliclass/](gliclass/) — pure-Kotlin host (byte-level BPE tokenizer read from `tokenizer.json`, the pipeline's request string with no truncation, memory-mapped float16 lookup with float32 upcast, label routing, the pipeline's float32 softmax / sigmoid) in a Compose app: text + labels (+ optional prompt) → every label's score, single- or multi-label, GPU / CPU selectable. On the Galaxy S26 (benchmark build, GPU FP32) the app is ready 0.59 s after process start, a request right after a cold start takes 8.05–8.38 ms end to end, and requests paced every 2 s a median 13.15 ms. On the JVM the Kotlin tokenizer reproduces the official token IDs on 552/552 requests and 261/261 edge strings. The same module is mirrored in the HF repo under `android/sample/`, next to the standalone Python host (`gliclass_litert.py`, no torch), the Kotlin block and the conversion scripts.
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-10-02 GLiClass-Edge section).

**Original project**: [Knowledgator/GLiClass](https://github.com/Knowledgator/GLiClass) (Apache-2.0); encoder [jhu-clsp/ettin-encoder-32m](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (MIT)

### Kev-0.8B (typed decisions)

[jaredpalmer/kev-0.8b](https://huggingface.co/jaredpalmer/kev-0.8b) (tag v1.0, Apache-2.0: a rank-16 LoRA and a
pointer head on Qwen3.5-0.8B-Base, Apache-2.0) answers typed questions about a state, a text or a JSON object:
**noul** (yes or no, as p(true)), **choice** (one of named options) and **score** (ordered levels, as the
expected level), with calibrated probabilities. Every question is one causal row,
`[state] state [question] instructions ([option] option [/option])… [decide]`, and the pointer head scores each
option from the hidden states at the decide token and at that option's closing token. The row graphs take `ids`
int32 `[1,L]` + `valid` float32 `[1,L]` and return `hidden` float32 `[1,L,1024]` for L = 64, 128, 256, 512, 1024
or 2048. Two shared-state pairs (states of up to 128 or 256 tokens, questions of up to 64) read the state once
and return the state's 48 tensors, then take each question's own tokens with them. The host tokenizes, builds the
rows, runs either each row on the smallest installed window that holds it or the state once and each question on
a pair, whichever it predicts to be quicker, and applies the pointer head (float32, temperature
2.3510958125672174) and the author's `to_answers`.

**Conversion:** each graph is a state-free row prefill. One call computes one row, the state plus one question,
from scratch: positions are constants, the mask is a constant causal mask plus `(1 − valid) × (−1e4)`, and no KV or
Gated DeltaNet state goes in or out, so Kev, which never decodes, needs no cache-update ops. The conversion run
swaps three classes of the transformers 5.14.1 Qwen3.5 text model (the Gated DeltaNet chunk kernel at rank ≤ 4,
1-D RoPE, the mask built from `valid`) and exports with litert-torch 0.9.4. The shipped V2 keeps the fully connected
weights in fp16 and the embedding table in int8: on 392 questions at L1024 it keeps the argmax on 377/377 rows
outside near-ties (max |Δp| 0.0104, the same on the Mac CPU, the Mac GPU and the S26 GPU at FP32 precision). Int8
fully connected weights and table (V1) moved probabilities by up to
0.0701 on the Mac GPU, and the GPU rejects an fp16 table (`EMBEDDING_LOOKUP: Empty quantization params`). GPU
default precision (fp16 activations) gave non-finite read-out rows with the original kernel (18 of 392 questions
on desktop Metal, 18 of 58 on the S26). The published graphs are the conversion run's final kernel: the Gated
DeltaNet chunk is computed with an inverse instead of a step-by-step loop, and softplus and exp are written so that
float16 storage stays finite. They stay finite at the default precision but miss the bar on desktop Metal (L128:
max |Δp| 0.0332, mean 3.59e-3), hence an explicit precision: they run at `FP16_WITH_FP32_ACCUM` (float16 storage,
float32 accumulation). Each shared-state pair is one file with two signatures, the state call and the question
step. Kev-4B converts the same way but did not fit the 12 GB Galaxy S26: with the original kernel at L1024 (FP32)
Android's low-memory killer stopped the process during the compile, and with the final kernel at L64
(`FP16_WITH_FP32_ACCUM`) the available memory fell to 1.2 GB during the compile and the run's memory guard stopped
it.

**On-device (Galaxy S26, LiteRT 2.2.0, debug build, verified):** every graph runs whole on the GPU delegate in one
partition at `FP16_WITH_FP32_ACCUM` (L64 3,912 nodes, L128 4,759, L256 6,019, L512 8,515, L1024 13,555, L2048
23,635; the pairs 4,975 / 6,235 + 3,965). In the sample app all 181 questions of the bundled gate (SemIf
authored144 and 12 invented requests) get row IDs identical to the author's fp32 oracle, and every graph keeps
the argmax on all rows outside near-ties: max |Δp| 0.00656 at L64, 0.00736 at L128, 0.00917 at L256, 0.00907 at
L512, 0.00804 at L1024 (40 rows), 0.0101 on the Ls128 pair (132 questions, the same with and without weight
sharing) and 0.0110 on the Ls256 pair (146 questions); the 9 rows that need L2048 reach 0.0093 (0.0015 at FP32).
CPU with four threads passes on the pair's opening 40 questions (max |Δp| 0.00525). With the GPU clock ceiling at
1,300 MHz, **one question takes a median 56.6 ms at L64, 102.2 ms at L128 and 196.3 ms at L256**, 388.8 ms at
L512 and 816.0 ms at L1024, timed from the input writes to the output read-back; at FP32 L128 takes 137.8 ms and
L256 272.1 ms. The bundled ticket takes 367 ms on the Ls128 pair and 463 ms on L256 + L128, and a five-question
request 429.6 ms on the pair with the weights held once per signature (623.3 ms when the two signatures share
them). 3–8 s into back-to-back calls the ceiling falls and calls take 1.7–2.1 times as long.

**On the NPU (Galaxy S26, Qualcomm HTP V81, LiteRT 2.2.0 JIT, verified):** L64, L128 and L256 run with
`CompiledModel.Options(Accelerator.NPU, Accelerator.CPU)`: the HTP takes every op but the int8 embedding lookup,
which runs on the CPU (`Replacing 2 out of 3 node(s) with delegate (DispatchDelegate)`). The sample app's gate
passes on all three: max |Δp| 0.0105 at L64 (34 rows), 0.0134 at L128 (147) and 0.0134 at L256 (172), argmax kept
on every row outside near-ties. From LiteRT's compile cache one question takes **45.1 ms at L64, 65.8 ms at L128
and 121.9 ms at L256** (the median of all 60 calls of a leg), and the bundled ticket 298 ms on L256 + L128. The
graph is compiled on the phone when it is not cached: 81.6 s at L64, 150.1–179.0 s at L128 and 298.2 s at L256,
then 1.27–1.28 GB per graph in the app's `cacheDir` and 0.8–2.5 s per later load. The shared-state pair's JIT
compile was stopped by Android's low-memory killer twice, so the pairs and L512 and larger windows stay on the
GPU.

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| Kev-0.8B L64 / L128 / L256 / L512 / L1024 / L2048, pairs Ls128 / Ls256 | [HF: litert-community/Kev-0.8B-LiteRT](https://huggingface.co/litert-community/Kev-0.8B-LiteRT) | 1,258,031,552 / 1,258,444,912 / 1,259,246,704 / 1,261,233,328 / 1,266,799,568 / 1,284,223,520 B; pairs 1,261,368,160 / 1,261,918,016 B; + 2,099,632 B pointer head + 19,989,325 B tokenizer.json | ids [1,L] + valid [1,L] → hidden [1,L,1024]; pair: `state_prefill_<Ls>` → 48 state tensors, `question_step_<Ls>_64` → hidden [1,64,1024]; → host pointer head → `to_answers` | GPU FP16_WITH_FP32_ACCUM; NPU + CPU for L64 / L128 / L256 (Qualcomm HTP; verified on the S26; CPU also verified) |

**Sample app**: [kev/](kev/) — pure-Kotlin host (byte-level BPE tokenizer read from the checkpoint's `tokenizer.json`, the author's request rendering and rows, the pointer head read from safetensors, `to_answers` with CPython's float `sum` and `round`) in a Compose app: a state + typed questions → an answer card per question with every option's probability and the graph it ran on, and the response JSON; GPU, NPU (L64 / L128 / L256, with the Qualcomm libraries in the APK) or CPU, three invented example requests. The default install is the L128 and L256 graphs and the Ls128 pair. For each request the app predicts, from its own S26 measurements, the time of the rows (each question on the smallest installed window that holds its row; two windows compiled at once only when both are L256 or smaller and Android reports at least 4,500,000 kB available) and of the pair (the state once, then 62–93 ms per question), and runs the smaller. The pair holds its weights once per signature when at least 6,500,000 kB are available before its compile (quicker, more memory) and shares one copy below that. On a desktop JVM the host equals the author's oracle on 402/402 questions (rows, readout indices and answers), and the pair's path gives the row path's answers on 312/312. On the Galaxy S26 the bundled ticket answers team `billing` 0.9258, refund 0.9457 and mood score 1.1844 on the pair in 367 ms (the author's fp32 model: 0.9256, 0.9459 and 1.1865).
Recipe notes: [docs/LITERT_CONVERSION_GUIDE.md](docs/LITERT_CONVERSION_GUIDE.md) (2026-10-04 Kev-0.8B section).

**Original project**: [jaredpalmer/kev](https://github.com/jaredpalmer/kev) (Apache-2.0); base model Qwen3.5-0.8B-Base (Apache-2.0)

### d1-omni-600M (typed decisions about text, photos and speech)

[LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) is a decision model by Liquid AI. It reads a state (a text, a photo or a voice note) and typed questions about it: **noul** (yes or no, as P(yes)), **choice** (one of named options) and **score** (ordered levels, as the expected level). Each answer is read from the scores at the options' `<mask>` markers, divided by the checkpoint's temperature for a text request, then a softmax; the model never generates text. A photo or a clip enters as prefix rows ahead of the text: the SigLIP2 vision tower and a projector turn each crop into rows, and an audio encoder turns one 16 kHz mono clip into rows. The LiteRT graphs store the fully connected weights in fp16 and compute in float32; the norms that overflow fp16 are rewritten in a form that is exact in float32.

**On-device (Galaxy S26, LiteRT 2.2.0, the sample app's debug build, verified):** the decision graphs (1,173/1,173 nodes), the T1001 audio graph (2,423/2,423), the vision tower (717/717) and the projector (5/5) each run whole on the GPU delegate in one partition. Against the provider's float32 probabilities on the model repository's public check sets (bar: max |Δp| ≤ 0.02, mean |Δp| ≤ 0.002, the same argmax outside near-ties), the decision graphs at FP32 pass on all 253 text rows that fit 128 or 256 positions: max |Δp| 0.00192 at L128 (210 rows) and 0.00120 at L256 (43 rows). At `FP16_WITH_FP32_ACCUM` one L128 row moves by 0.0400 on every repeat, so the app compiles the decision graphs at FP32. End to end from the phone's own audio and picture steps, with the audio graph, the tower and the projector at `FP16_WITH_FP32_ACCUM`, 18 audio rows reach max |Δp| 0.00138 and 12 picture rows 0.00154. The model card records 4 of the 210 L128 rows over 0.02 on the NPU (Qualcomm HTP, JIT) and does not recommend it for this model; the app has no NPU path.

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| d1-omni-600M decision graphs L128 / L256 / L512 / L1024 / L2048 / L4096, vision tower and projector, audio encoders T501 / T1001 / T2001 / T3001 | [HF: litert-community/d1-omni-600M-LiteRT](https://huggingface.co/litert-community/d1-omni-600M-LiteRT) | 896.3 / 896.3 / 896.4 / 896.7 / 897.2 / 898.3 MB per decision graph; tower 171.6 MB, projector 16.8 MB; audio encoders 221.1 / 225.5 / 234.2 / 242.9 MB; + 4.7 MB tokenizer.json | decide: ids [1,L] + prefix [1,L,1024] + media / pad / keep_right [1,L] + qtype_onehot [1,3] → scores [1,L]; tower: pixels [1,1024,768] + pos [1,1024,768] + mask [1,1024] → features [1,1024,768]; projector: soft [1,256,3072] → prefix [1,256,1024]; audio: mel [1,128,T] + mel_valid [1,T] + v1 / v2 / v3 → prefix [1,T3,1024]; → host read-out at the option markers | GPU: decision graphs FP32 (verified on the S26: L128 and L256 on 253 text rows, L2048 on 3 picture rows); tower and projector FP16_WITH_FP32_ACCUM (12 picture rows); audio encoders FP16_WITH_FP32_ACCUM (T1001, 18 audio rows) |

**Sample app**: [d1omni/](d1omni/) — pure-Kotlin host (byte-level BPE tokenizer read from `tokenizer.json`; ports of the provider's `prompt.py`, of the model repository's Python host, of the provider's mel front end in float64 and of the host's picture preprocessing, tap for tap) in a Compose app with four screens: Voice (Record from the microphone at 16 kHz mono, Pick WAV, Play), Photo (the four pictures added most recently, or Browse… for the system picker), Message (a text field) and Summary. Each screen's questions are editable, Load sample fills the screens with an invented pet-grooming shop's customer, and Decide shows each answer with its probability and the input's milliseconds. The install script copies the eight files the app needs: `contract.json`, `tokenizer.json`, the L128 and L256 decision graphs, the T1001 audio graph (clips up to 10 s), the tower, the projector and the position table. On the Galaxy S26 in airplane mode, at the precisions above, with the taps and typing sent through adb: an 8.3 s recording through the phone's microphone of the sample line played from a Mac speaker gives booking 1.000 in 153 ms, the sample's dog photo picked from the recent pictures gives dog 1.000 in 211 ms, and an 82-character typed message gives yes 0.999 and billing 0.939 in 96 ms. Each time runs from the input's samples, file bytes or text to its last answer; each answer matches the model repository's Python host on the same input within |Δp| 1.31e-6. The five graphs load in 10.4 s. On the phone, the app's mel equals the Python host's float64 mel bit for bit on the six public clips, and its decoded pictures and tower inputs equal the Python host's on the five public pictures (PNG files).
Conversion scripts and steps: [d1_omni_work/](https://github.com/john-rocky/hf-to-litertlm/tree/main/d1_omni_work) in john-rocky/hf-to-litertlm.

**Original project**: [LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M), by Liquid AI, under the LFM Open License v1.0, which limits commercial use by organizations with annual revenue of US$10 million or more. The LiteRT conversion is not affiliated with Liquid AI. The sample's `LICENSE` is the same licence, as the sample ports the provider's `prompt.py` and `audio.py`; its `NOTICE` lists the changes.

### d1-2B (typed reads and decisions about text, JSON and photos)

[LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) is a decision model by Liquid AI. It reads a state (a text, a JSON value, a photo, or a mix) and up to 16 typed questions after it in one forward pass, without generating tokens. Besides yes/no (`noul`), `choice` (one or several of named options), `score`, a number on a grid with an interval, and boxes in a photo, it reads values out of the state: a text, a number or a date with the span it came from and the probability that it is there (`found`), absent when the state does not hold it. Each answer is read from the hidden state at the question's slots: options through the output embedding rows and the checkpoint's calibration, reads through a pointer over the state's positions.

**Conversion:** the decision graph takes the embedding rows of a sequence (looked up on the host from a bfloat16 table) and its two attention masks, and returns the hidden states; one file per sequence length (128, 256, 512, 1,024, 2,048, and 4,096 and 6,144 with query blocks of 1,024), or one eight-signature file that holds the seven lengths and a graph that runs eight sequences of up to 128 tokens in one call, over one copy of the weights. The picture tower takes 16 × 16 patches on a fixed canvas and returns one row per 2 × 2 block of patches, one file per canvas. The graphs store the fully connected weights in float16 and compute in float32. On an Apple M4 Max on Metal at FP32, through the model repository's Python host, the answers on 520 check records agree with Liquid AI's model code in the source repository, run in float32 (no argmax change, max |Δp| 3.47e-05).

**On-device (LiteRT 2.2.0 harness, GPU at FP32 with constant tensor sharing, one graph call from the input writes to the read-back):** Galaxy S26 (12 GB), per-length files, every node on the GPU in one partition (2,062 / 2,062 decision, 825 / 825 tower): 366.4 ms at L128, 645.7 ms at L256, the tower at 24 × 24 patches 112.2 ms (timed without sharing). Pixel 11 Pro (16 GB): 736.8 ms at L128 and 1,047.0 ms at L256, timed on a file of the seven length graphs, which gives the same outputs as the eight-signature file; the tower 274.4 ms (timed without sharing); the eight-signature file compiles all eight signatures in 25.2 s. Without constant tensor sharing, compiling a per-length file on the Pixel 11 Pro peaked at 10.7 to 10.9 GiB against the harness app's 8 GiB memory limit: the 256- and 512-token files were killed while compiling, the 128-token file after one run. On the 12 GB Galaxy S26 the test's memory guard stopped the eight-signature file's compile 22.6 s in, when MemAvailable fell to 1,488,000 kB (the guard: 1,500,000 kB); the sample app refuses that file before compiling (7.2 GB available, 9.3 GB needed).

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| d1-2B decision graphs L128 / L256 / L512 / L1024 / L2048 / L4096 / L6144 (one file per length, or with the eight-sequence graph in the eight-signature file), picture towers per canvas | [HF: litert-community/d1-2B-LiteRT](https://huggingface.co/litert-community/d1-2B-LiteRT) | 2,934,923,056 to 2,961,934,864 B per length file, 2,998,830,272 B the eight-signature file; towers 377,919,584 to 381,224,224 B; + 524,288,128 B embedding table (bfloat16) + 17,908,258 B tokenizer.json | decide: embeds [1,L,2048] + sees_q / sees_k [1,L,66] → hidden [1,L,2048]; tower: patches [1,GH·GW,768] + valid [1,GH·GW,1] → features [1,GH·GW/4,2048]; → host read-out at the question slots | GPU at FP32 with constant tensor sharing (Galaxy S26: per-length files; Pixel 11 Pro: the eight-signature file); Metal at FP32 on the Mac |

**Sample app**: [d1-2b/](d1-2b/) — pure-Kotlin host (byte-level BPE tokenizer with offsets read from `tokenizer.json`; ports of the model's prompt, answer readers, calibration, box reader and parser of numbers and dates, and of the picture preprocessing) in a Compose app: paste a text or a JSON record or add a photo, write typed questions in cards (all ten types), and Decide shows every answer under its question, the values it read highlighted in the state and the boxes drawn on the photo, with the call's milliseconds on the phone. Five bundled examples: a photo (the first), an appointment text, a delivery notice, a water bill and an order record in JSON. A JVM test gives the Kotlin host the graph outputs the model's Python host read and checks the result: identical token sequences and pixel values, probabilities within 1.5e-6. The app runs the eight-signature file on a 16 GB phone and the per-length files on a 12 GB phone.
Conversion scripts: [conversion/](https://huggingface.co/litert-community/d1-2B-LiteRT/tree/main/conversion) in the model repository.

**Original project**: [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B), by Liquid AI, under the LFM Open License v1.0, which limits commercial use by organizations with annual revenue of US$10 million or more. The LiteRT conversion is not affiliated with Liquid AI. The sample's `LICENSE` is the same licence, as the sample ports the model's Python code; its `NOTICE` lists the changes.

### d1-Omni-2B (typed reads and decisions about recordings, text and photos)

[LiquidAI/d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B) is a decision model by Liquid AI for text, pictures and audio, built on [LiquidAI/LFM3-Omni-2B](https://huggingface.co/LiquidAI/LFM3-Omni-2B). It reads a state (a text, a JSON value, pictures, audio clips, or only the media) and named questions, written or spoken, and returns typed answers from one forward pass, without generating tokens: yes/no (`noul`), one or several of named options (`choice`), an ordered level (`score`), a text, number or date read from the state with its span and P(found), an estimate with an interval, and boxes in a picture. A clip enters as its log-mel features through an audio encoder that gives one token per 8 feature frames; a spoken question is a clip in the place of the question's text.

**Conversion:** the decision graph takes the embedding rows of a sequence (looked up on the host from a bfloat16 table) and its two attention masks, and returns the hidden states; one file per sequence length (128 to 6,144 tokens), or one eight-signature file that holds the seven lengths and a graph that runs eight sequences of up to 128 tokens in one call, over one copy of the weights. Four decision files are also compiled ahead of time for the NPU of the Qualcomm SM8850 (Galaxy S26): 128, 256 and 512 tokens and the eight-sequence graph. The picture tower comes as one file per canvas and the audio encoder as one file per clip length (504, 1,000, 2,000 and 3,000 feature frames, up to 30.015 s); a longer clip is refused, never cut. On an Apple M4 Max on the CPU and on Metal at FP32, through the model repository's Python host, the answers on 523 text and picture requests and 67 audio requests agree with Liquid AI's model code run in float32 (probabilities within 1.32e-5 on text and pictures and within 0.000198 with audio).

**On-device (the model repository's device checks, LiteRT 2.2.0, one graph call from the input writes to the read-back):** Galaxy S26 (12 GB), the decision graph on the NPU in a test runner on the C API, the whole graph in one dispatch node, and the audio encoder on the GPU at FP32: one question 67.0 ms, a 10 s clip and one question 131.6 ms (25.9 ms audio encoder + 105.7 ms decision graph), loading the 128-token NPU file 1.0 to 2.1 s; against the provider's float32 code the NPU (float16) kept the yes / no, choice and score probabilities of the 128-, 256- and 512-token files within 0.0067. Pixel 11 Pro (16 GB), the GPU at FP32 with constant tensor sharing: one question 733.6 ms, a 10 s clip and one question 1,111.9 ms (85.1 + 1,026.8 ms); the eight-signature file compiles all eight signatures in 26.1 s.

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| d1-Omni-2B decision graphs L128 / L256 / L512 / L1024 / L2048 / L4096 / L6144 (one file per length, or with the eight-sequence graph in the eight-signature file), NPU decision files for the SM8850 (L128 / L256 / L512 / eight sequences), picture towers per canvas, audio encoders T504 / T1000 / T2000 / T3000 | [HF: litert-community/d1-Omni-2B-LiteRT](https://huggingface.co/litert-community/d1-Omni-2B-LiteRT) | 2,934,923,056 to 2,961,934,864 B per length file, 2,998,830,272 B the eight-signature file; NPU files 2,970,355,376 to 3,087,439,584 B; towers 377,915,232 to 381,219,856 B; audio encoders 231,210,512 to 232,543,376 B; + 524,288,128 B embedding table (bfloat16) + 17,908,634 B tokenizer.json | decide: embeds [1,L,2048] + sees_q / sees_k [1,L,66] → hidden [1,L,2048]; tower: patches [1,GH·GW,768] + valid [1,GH·GW,1] → features [1,GH·GW/4,2048]; audio: mel [1,T,128] + valid [1,T,1,1] → features [1,T/8,2048]; → host read-out at the question slots | Galaxy S26: decision graph on the NPU (ahead-of-time files, Qualcomm dispatch library), tower and audio on the GPU at FP32; Pixel 11 Pro: GPU at FP32 with constant tensor sharing (the eight-signature file); Metal at FP32 on the Mac |

**Sample app**: [d1-omni-2b/](d1-omni-2b/) — the d1-2B sample's pure-Kotlin host with the audio path added (a line-by-line port of the model repository's feature extractor: pocketfft's real FFT, transformers' Slaney mel filters and SLEEF's float32 functions as PyTorch runs them, and the model's resampler and WAV reader) in a Compose app: record from the microphone (up to 30 s) or pick a WAV file, add a text or a JSON record and a photo, write typed questions in cards (all ten types) or ask them aloud, and Decide shows every answer under its card, with the call's milliseconds, tokens, graph length and accelerator. On a Galaxy S26 the decision graph runs on the NPU (Qualcomm's runtime libraries go into the APK at build time, outside git; without them it runs on the GPU and says so), on other phones on the GPU at FP32. A JVM test gives the Kotlin host the clips and graph outputs the model's Python host read, on 15 requests with 24 clips (spoken questions, a 44.1 kHz stereo file and the 30.015 s limit among them): identical token sequences and audio rows, features within 2.6e-4, probabilities within 1.4e-6.
Conversion scripts: [conversion/](https://huggingface.co/litert-community/d1-Omni-2B-LiteRT/tree/main/conversion) in the model repository.

**Original project**: [LiquidAI/d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B), by Liquid AI, under the LFM Open License v1.0, which limits commercial use by organizations with annual revenue of US$10 million or more. The LiteRT conversion is not affiliated with Liquid AI. The sample's `LICENSE` is the same licence, as the sample ports the model's Python code; its `NOTICE` lists the changes.

### d1-3B (typed decisions, desktop)

[LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B) is a decision model by Liquid AI, post-trained from [LiquidAI/LFM2.5-VL-3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B). It reads a state (text, a JSON value, pictures, or a mix) and named questions about it: yes/no (`noul`), a pick from named options (`choice`) and an ordered rating (`score`, 2 to 10 levels). For each question it returns the probability of every option, read from the logits of a few option tokens at the prompt's last position. It never generates text.

**Conversion:** the LFM2 hybrid text decoder (30 layers: 22 short-convolution and 8 grouped-query attention) was exported with litert-torch 0.9.4 from the float32 weights, its attention written as batched matrix products with an additive mask and constant rotary tables. ai-edge-quantizer 0.9.0 stores the FULLY_CONNECTED weights in float16 (a pair's one-hot rotary pick stays float32), and activations stay float32. Six row graphs take rows of up to 128, 256, 512, 1,024, 2,048 and 4,096 tokens, one row per question. Three shared-state pairs read a state of up to 64, 128 or 256 tokens once, then each question from it. The SigLIP2 picture tower and the projector are two more graphs; the host resizes the tower's position table and does the projector's 2 × 2 unshuffle. On an Apple M4 Max, on the CPU and on Metal at float32 precision, every file gave the most likely option of the provider's float32 code on every test question it holds, with probabilities within 1.02e-5 on text and 3.39e-5 on the three test requests with pictures.

**On the Mac (Apple M4 Max, 128 GB, macOS 27.0, ai-edge-litert 2.2.0, Python CompiledModel API, Metal at float32 precision, 2026-10-09):** the source model card's three-question example takes a median 153.9 ms on the 64-token pair, and its photo with one question 389.3 ms on the tower, the projector and the 512-token row graph (medians of 20 requests; each time covers every input write, graph run and output read-back). The files are for desktops and laptops. On a 12 GB Galaxy S26, the GPU and CPU delegates accepted an earlier 5.14 GB form of the 256-token row graph, but the phone ran short of memory during the compile and the app's memory guard stopped it.

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| d1-3B L128 / L256 / L512 / L1024 / L2048 / L4096, pairs Ls64 / Ls128 / Ls256, picture tower and projector | [HF: litert-community/d1-3B-LiteRT](https://huggingface.co/litert-community/d1-3B-LiteRT) | 4,871,345,568 to 4,940,420,512 B per text graph; tower 825,613,520 B, projector 27,281,424 B; + 524,288,104 B embedding table (bfloat16) + 17,905,750 B tokenizer.json | embeds [1,L,2048] + valid [1,L] → hidden [1,L,2048]; pair: `state_prefill_<Ls>` → 38 state tensors, `question_step_<Ls>_<Lq>` → hidden [1,Lq,2048]; tower: pixels [1,1024,768] + pos [1,1024,1152] + mask [1,1024] → features [1,1024,1152]; projector: soft [1,256,4608] → mm [1,256,2048]; → host read-out over the options' tokens | GPU (Metal) at float32 precision; CPU (XNNPACK); verified on an Apple M4 Max |

**Sample app**: [d1-3b/](d1-3b/) — a Mac app in Python. Paste or type a state (text or JSON), add a photo, write the questions with their options and press Decide: every question comes back at once, with a probability for each option and the request time. It runs on Apple silicon; the default download is 16.1 GB, and the app process held 32.2 GB of memory with its four graphs compiled. For a screen recording, the app can also play two scenes by itself, typing into the same fields and pressing the same buttons; its scripts then check the recording against the run.
Conversion scripts and steps: [conversion/](https://huggingface.co/litert-community/d1-3B-LiteRT/tree/main/conversion) and [REPRODUCE.md](https://huggingface.co/litert-community/d1-3B-LiteRT/blob/main/REPRODUCE.md) in the model repository.

**Original project**: [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B) and its base model [LiquidAI/LFM2.5-VL-3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B), by Liquid AI, under the LFM Open License v1.0, which limits commercial use by organizations with annual revenue of US$10 million or more. The LiteRT files are a community conversion and are not affiliated with Liquid AI. The sample's code is Apache-2.0.

### clef-flash (typed decisions, desktop)

[Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) is a decision model by Cloudflare, post-trained from [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). It reads a state (text, a JSON value, pictures or video; this conversion takes one picture) and typed questions about it: yes/no (`noul`), a pick from named options (`choice`) and an ordered rating (`score`). A joint head reads the final hidden states of the whole request and scores every option of every question at once. It never generates text.

**Conversion:** the Qwen3.5 text decoder (32 layers: 24 GatedDeltaNet and 8 gated full-attention) was exported with litert-torch 0.9.4 from the float32 weights, the GatedDeltaNet recurrence written as a chunked kernel of 64 positions and the rotary tables as inputs. ai-edge-quantizer 0.9.0 stores the FULLY_CONNECTED weights in float16, and activations stay float32. Five row graphs take requests of up to 256, 512, 1,024, 2,048 and 4,096 tokens: the request's embeddings and rotary tables in, the hidden states after the final norm out. Two vision towers read a picture at a 256 px or a 448 px square tile. A Python host without PyTorch builds the request's tokens, writes the embedding rows, computes the positions and runs the joint head in NumPy. On an Apple M4 Max on Metal at float32 precision, through the host and the files of the repository, every test question gave the provider's most likely option (545 of 545 questions that are not near ties, and all 5 near ties, on 243 runs), with probabilities within 1.08e-5 on text and 1.65e-3 with a picture.

**On the Mac (Apple M4 Max, 128 GB, macOS 27.0, ai-edge-litert 2.2.0, Python CompiledModel API, Metal at float32 precision, 2026-10-21):** a request of 236 tokens takes a median 360.7 ms on the 256-token row graph, one of 1,007 tokens 1,346.9 ms on the 1,024-token one, and a request with one photo at the 448 px tile (688 tokens) 1,493.8 ms (medians of 20 requests, each covering the host's work, every graph call and the joint head). The files are for desktops and laptops: one row graph holds about 13.8 GB of float16 weights, and the model was not run on a phone.

| Model | Download | Size | Input → Output | Delegate |
|---|---|---|---|---|
| clef-flash L256 / L512 / L1024 / L2048 / L4096, vision towers for 256 / 448 px tiles | [HF: litert-community/clef-flash-LiteRT](https://huggingface.co/litert-community/clef-flash-LiteRT) | 13,847,841,008 to 13,936,871,792 B per row graph; towers 907,587,008 / 907,891,136 B; + 2,034,237,544 / 2,034,237,536 B bfloat16 embedding and output tables, 243,538,016 B joint head, 19,989,325 B tokenizer.json | embeds [1,L,4096] + valid [1,L] + cos / sin [1,L,64] → hidden [1,L,4096]; tower: patches [1,N,1536] + pos [1,N,1152] → rows [1,N/4,4096], N = 256 (256 px tile) or 784 (448 px); → host joint head | GPU (Metal) at float32 precision; CPU (XNNPACK); verified on an Apple M4 Max |

**Sample app**: [clef-flash/](clef-flash/) — a Mac app in Python. Paste or type a state (text or JSON), add a photo and pick the tile it is read at, write the questions with their options and press Decide: every question comes back at once, with a probability for each option and the request time. It runs on Apple silicon; the default download is 20.0 GB (the 1,024-token row graph, both towers, the tables and the host), and the app process's peak memory footprint was 68.5 GB, 34.1 GB once its three graphs were compiled. Its scripts press every bundled example through the editor and hold the answers to the provider's float32 answers, and the app can play one scene by itself for a screen recording, checked against the run. A second app, [clef-flash/home/](clef-flash/home/), sets every device of a drawn house (the light, the curtains, the TV, the air conditioner, the front door) from one wish such as "Movie night", in one call: 704.9 to 723.4 ms per bundled wish on the 512-token row graph (median of five presses each). A third, [clef-flash/mac/](clef-flash/mac/), takes explicit commands about seven devices of the Mac itself with the questions of the Decision Index's home appliance benchmark and sets the Mac through a fixed table: 2,795.2 to 2,899.6 ms per bundled command on the 2,048-token row graph (median of five presses each); on ten held-out commands, 94.0 % of the questions right and 2 of the 10 commands with every question right.
Conversion scripts and steps: [conversion/](https://huggingface.co/litert-community/clef-flash-LiteRT/tree/main/conversion) and [REPRODUCE.md](https://huggingface.co/litert-community/clef-flash-LiteRT/blob/main/REPRODUCE.md) in the model repository.

**Original project**: [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) and its base model [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), both under the Apache License 2.0. The LiteRT files are a community conversion and are not affiliated with Cloudflare. The sample's code is Apache-2.0.

# Text Generation (LLM)

> **Conversion recipes** (official `litert-torch` `export_hf`, no fork — blockwise int4 + OCTAV, `externalize_embedder`, simple chat templates): [`text-generation/`](text-generation/).
>
> **Android**: to run a model below in your own app, add `com.google.ai.edge.litertlm:litertlm-android` (the LiteRT-LM Kotlin API, [guide](https://ai.google.dev/edge/litert-lm/android)) and load its `model.litertlm`.

### Falcon3-3B-Instruct

[tiiuae/Falcon3-3B-Instruct](https://huggingface.co/tiiuae/Falcon3-3B-Instruct) converted to **LiteRT-LM** (`.litertlm`) for fully on-device chat. Dense `LlamaForCausalLM`, so it rides the official converter/runtime with no custom code. **int4 (blockwise-128) at parity with bf16** — GSM8K (n=100, greedy): LiteRT int4 **77%** ≈ MLX 4-bit 76% ≈ bf16 75%. Runs on **iPhone 17 Pro at ~27 tok/s** (Metal GPU).

| Type | Model | Size | Quant | Quality (GSM8K) | Source | License |
|---|---|---|---|---|---|---|
| LLM | [model.litertlm](https://huggingface.co/mlboydaisuke/Falcon3-3B-Instruct-LiteRT/resolve/main/model.litertlm) | ~1.7 GB | int4 blockwise-128 + int8 emb | 77% (≈ bf16 75%) | [tiiuae/Falcon3-3B-Instruct](https://huggingface.co/tiiuae/Falcon3-3B-Instruct) | [Falcon LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html) |

**Run it**: via the [LiteRT-LM Swift sample app](https://github.com/john-rocky/swift-litert-lm) (model picker → *Falcon3-3B Instruct*), or any [LiteRT-LM](https://github.com/google-ai-edge/litert-lm) runtime. The `.litertlm` bundles the tokenizer and prompt template — no extra files. (This is an LLM `.litertlm` run by the LiteRT-LM runtime, not the `.tflite` / `CompiledModel` path above.)

**HF model**: [mlboydaisuke/Falcon3-3B-Instruct-LiteRT](https://huggingface.co/mlboydaisuke/Falcon3-3B-Instruct-LiteRT)

**Original project**: [tiiuae/Falcon3-3B-Instruct](https://huggingface.co/tiiuae/Falcon3-3B-Instruct) | [Falcon LLM License](https://falconllm.tii.ae/falcon-terms-and-conditions.html)

### Llama-3.2-3B-Instruct

Built with Llama. [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) converted to **LiteRT-LM** (`.litertlm`) for fully on-device chat. Dense `LlamaForCausalLM`, converted with the **official** litert-torch — no custom code. **int4 (blockwise-32) at parity** — GSM8K (n=100, greedy): LiteRT int4 **73%** == MLX 4-bit 73% (−5 pt vs bf16 78%). Runs on **iPhone 17 Pro at ~18.5 tok/s** (Metal GPU, loads in 8.8 s).

| Type | Model | Size | Quant | Quality (GSM8K) | Source | License |
|---|---|---|---|---|---|---|
| LLM | [model.litertlm](https://huggingface.co/mlboydaisuke/Llama-3.2-3B-Instruct-LiteRT/resolve/main/model.litertlm) | ~2.1 GB | int4 blockwise-32 + int8 emb (externalized) | 73% (== MLX-4bit, bf16 78%) | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/) |

**Run it**: via the [LiteRT-LM Swift sample app](https://github.com/john-rocky/swift-litert-lm) (model picker → *Llama-3.2-3B Instruct*), or any [LiteRT-LM](https://github.com/google-ai-edge/litert-lm) runtime. The `.litertlm` bundles the tokenizer and prompt template — no extra files.

**iOS note**: exported with `externalize_embedder=True` so the embedding is its own section — a 28-layer 3B's single weights section otherwise exceeds the iOS ~2 GiB `mmap` limit (engine-create fails). This is the generic equivalent of Gemma's per-layer-embedding mmap; it also dedups the tied embedding (2.48 GB → 2.1 GB). Desktop/Mac load the un-split model fine.

**HF model**: [mlboydaisuke/Llama-3.2-3B-Instruct-LiteRT](https://huggingface.co/mlboydaisuke/Llama-3.2-3B-Instruct-LiteRT)

**Original project**: [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/)

### Ministral-3-3B-Instruct-2512

[mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) converted to **LiteRT-LM** (`.litertlm`) for fully on-device chat. Dense `Ministral3ForCausalLM` (YaRN RoPE); the source is multimodal, so only the text decoder is exported (vision tower dropped) — it then rides the existing converter/runtime with no custom code. **int4 (blockwise-32 + OCTAV) at parity** — GSM8K (n=100, greedy): LiteRT int4 **85%** (−4 pt vs bf16 89%). Runs on **iPhone 17 Pro at ~17.6 tok/s** (Metal GPU, loads in 7.6 s). Apache-2.0.

| Type | Model | Size | Quant | Quality (GSM8K) | Source | License |
|---|---|---|---|---|---|---|
| LLM | [model.litertlm](https://huggingface.co/mlboydaisuke/Ministral-3-3B-Instruct-2512-LiteRT/resolve/main/model.litertlm) | ~2.3 GB | int4 blockwise-32 + OCTAV + int8 emb (externalized) | 85% (−4 pt, bf16 89%) | [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Apache-2.0 |

**Run it**: via the [LiteRT-LM Swift sample app](https://github.com/john-rocky/swift-litert-lm) (model picker → *Ministral-3-3B Instruct*), or any [LiteRT-LM](https://github.com/google-ai-edge/litert-lm) runtime. The `.litertlm` bundles the tokenizer and prompt template (Mistral `[INST]…[/INST]`, EOS `</s>` — not ChatML) — no extra files.

**iOS note**: exported with `externalize_embedder=True` so the embedding is its own section — the text decoder's single ~2.55 GiB weights section otherwise exceeds the iOS ~2 GiB `mmap` limit. Drops the main section to ~1.8 GiB (and dedups the tied embedding, 2.74 → 2.34 GB).

**HF model**: [mlboydaisuke/Ministral-3-3B-Instruct-2512-LiteRT](https://huggingface.co/mlboydaisuke/Ministral-3-3B-Instruct-2512-LiteRT)

**Original project**: [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Apache-2.0

### SmolLM3-3B

[HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) converted to **LiteRT-LM** (`.litertlm`) for fully on-device chat. Dense `SmolLM3ForCausalLM` (GQA + **NoPE**, rotary disabled every 4th layer) — the per-layer NoPE lowers to generic ops through the official converter with no custom code. **int4 (blockwise-32 + OCTAV) — the tightest parity of the four** — GSM8K (n=100, greedy): LiteRT int4 **81%** == bf16 **81%** (0.0-pt drop). Runs on **iPhone 17 Pro at ~22.5 tok/s** (Metal GPU, loads in 7.7 s). Apache-2.0.

| Type | Model | Size | Quant | Quality (GSM8K) | Source | License |
|---|---|---|---|---|---|---|
| LLM | [model.litertlm](https://huggingface.co/mlboydaisuke/SmolLM3-3B-LiteRT/resolve/main/model.litertlm) | ~1.9 GB | int4 blockwise-32 + OCTAV + int8 emb (externalized) | 81% (== bf16 81%, 0-pt) | [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Apache-2.0 |

**Run it**: via the [LiteRT-LM Swift sample app](https://github.com/john-rocky/swift-litert-lm) (model picker → *SmolLM3-3B*), or any [LiteRT-LM](https://github.com/google-ai-edge/litert-lm) runtime. The `.litertlm` bundles the tokenizer and prompt template (bare ChatML — SmolLM3 emits a short `<think>` block then the answer) — no extra files.

**iOS note**: exported with `externalize_embedder=True` (drops the main weights section to ~1.61 GiB, under the iOS ~2 GiB single-section `mmap` limit).

**HF model**: [mlboydaisuke/SmolLM3-3B-LiteRT](https://huggingface.co/mlboydaisuke/SmolLM3-3B-LiteRT)

**Original project**: [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Apache-2.0

### Qwen3.8-27B (Mac chat app)

[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) as one 15.4 GB **LiteRT-LM** (`.litertlm`) file, run by a SwiftUI chat app on the Mac's GPU through Google's LiteRT-LM Swift package (0.18.1) — no Python, no server. In the app on a Mac Studio M4 Max it decodes at about 18.4 tokens per second, the engine using up to 25 GB of memory, and it gives the model card's answers to its eight check questions and its three-turn conversation word for word. Text only, thinking off.

| Type | Model | Size | Quant | Runs on | Source | License |
|---|---|---|---|---|---|---|
| LLM | [Qwen3.8-27B_mixed_int4.litertlm](https://huggingface.co/litert-community/Qwen3.8-27B/resolve/main/Qwen3.8-27B_mixed_int4.litertlm) | 15.4 GB | int4 blockwise-128 + int8 embedding and lm_head | Apple Silicon Mac, 32 GB of memory or more | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache-2.0 |

**Sample app**: [litertlm-chat-mac/](litertlm-chat-mac/) — open the `.litertlm`, ask; one engine process per conversation (macOS, SwiftUI, XcodeGen).

**HF model**: [litert-community/Qwen3.8-27B](https://huggingface.co/litert-community/Qwen3.8-27B)

**Original project**: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Apache-2.0

### MiniCPM5-15B-A2.5B (Mac coding agent)

[openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) as one 8.3 GB **LiteRT-LM** (`.litertlm`) file with a 16,384-token context, driving a coding agent on the Mac's GPU: a local web page where the model works on a copy of a Python project, runs its tests and edits the code. The model's commands run in a macOS sandbox with no network.

| Type | Model | Size | Quant | Runs on | Source | License |
|---|---|---|---|---|---|---|
| LLM (MoE) | [MiniCPM5-15B-A2.5B_16k.litertlm](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-16k-LiteRT/resolve/main/MiniCPM5-15B-A2.5B_16k.litertlm) | 8.3 GB | routed experts int4; every fully connected layer and the token table int8 | Apple Silicon Mac (tested: M4 Max) | [openbmb/MiniCPM5-15B-A2.5B-LiteRT](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-LiteRT) `sparse_mixed/minicpm5-sparse_mixed.litertlm`, same weights | Apache-2.0 |

**Sample app**: [minicpm5-agent-mac/](minicpm5-agent-mac/): its bundled example has five failing tests (macOS, LiteRT-LM Python package).

**HF model**: [mlboydaisuke/MiniCPM5-15B-A2.5B-16k-LiteRT](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-16k-LiteRT)

**Original project**: [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | Apache-2.0

### Inkling-2-Mini (Mac photo questions)

[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) as one 19.91 GB **LiteRT-LM** (`.litertlm`) file for text and image input, on the Mac's GPU: a local web page where you put in a photo, type a question, and the model answers beside it.

| Type | Model | Size | Quant | Runs on | Source | License |
|---|---|---|---|---|---|---|
| VLM (MoE) | [Inkling-2-Mini_mixed_int4_moe_gpu.litertlm](https://huggingface.co/litert-community/Inkling-2-Mini/resolve/main/Inkling-2-Mini_mixed_int4_moe_gpu.litertlm) | 19.91 GB | experts int4 blockwise 32 in layers 0–19 and int8 per channel in layers 20–23; attention, most other linear layers and lm_head int8 per channel | Apple Silicon Mac (tested: M4 Max) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`, converted | Apache-2.0 |

**Sample app**: [inkling-photo-mac/](inkling-photo-mac/): its bundled example is a receipt (macOS, `litert-lm-nightly` Python package).

**HF model**: [litert-community/Inkling-2-Mini](https://huggingface.co/litert-community/Inkling-2-Mini)

**Original project**: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Apache-2.0

### Qwen4-35B-A3B (Mac Downloads agent)

[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as one 29.4 GB **LiteRT-LM** (`.litertlm`) file, driving a local agent on the Mac's GPU: a web page where the model works on a copy of a Downloads folder: it decides which images to open, sorts the files into folders, renames receipts by date and shop and lists them in `expenses.csv`. At the end the page shows each row next to an image it picks by the row's date and shop name (a guess that can be wrong or missing), so the rows can be checked by eye.

**Sample app**: [qwen4-agent/](qwen4-agent/): `python3 tidy.py ~/Downloads` with `litert-lm serve` running (macOS, LiteRT-LM nightly).

**HF model**: [litert-community/Qwen4-35B-A3B](https://huggingface.co/litert-community/Qwen4-35B-A3B)

**Original project**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache-2.0

### Qwen4-35B-A3B (Mac screenshot finder)

The same [litert-community/Qwen4-35B-A3B](https://huggingface.co/litert-community/Qwen4-35B-A3B) file behind a local web page on the Mac's GPU: you point it at a folder of screenshots and type a question ("Find the screenshot with my flight confirmation number."). The model gets every screenshot in one prompt, names the one that answers it and reads out the detail, and the page shows that screenshot. Tested with 150 screenshots in one folder.

**Sample app**: [qwen4-screenshots/](qwen4-screenshots/): `python3 server.py ~/Desktop/Screenshots` with `litert-lm serve` running (macOS, LiteRT-LM nightly).

**HF model**: [litert-community/Qwen4-35B-A3B](https://huggingface.co/litert-community/Qwen4-35B-A3B)

**Original project**: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Apache-2.0

# Translation

### Hy-MT3-1.8B

[tencent/Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B), Tencent's translation model for 102 languages, as one **LiteRT-LM** file. After a 1,024-token prefill it decodes 26.27–26.82 tokens/s on the GPU of a Snapdragon Galaxy S26 and 13.90–14.01 tokens/s on the GPU of a Pixel 11 Pro. The file's context is 4,096 tokens, prompt and translation together, so split longer texts.

| Type | Model | Size | Quant | Runs on | Source | License |
|---|---|---|---|---|---|---|
| Translation model | [Hy-MT3-1.8B_int8.litertlm](https://huggingface.co/litert-community/Hy-MT3-1.8B/resolve/e5979123dc5c341fe7a1247585aa62109ee3b92b/Hy-MT3-1.8B_int8.litertlm) | 1.83 GB | int8 weights in the fully connected layers and the embedding table | Snapdragon Galaxy S26 and Pixel 11 Pro (CPU and GPU), Mac; LiteRT-LM 0.20.0 | [tencent/Hy-MT3-1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B) | Apache-2.0 |

**Sample app**: [hy-mt3-offline-translator/](hy-mt3-offline-translator/) — translates text between English and one of Chinese, Japanese, German, French, Korean, Hindi, Thai or Arabic, in either direction. It downloads the model once, then translates with no network.

# Projects using these models and recipes

- [PocketTTS-LiteRT](https://github.com/geneing/PocketTTS-LiteRT) — Pocket TTS (Kyutai) on Android with LiteRT. It was extracted from its author's fork of this repository and builds on the [`pockettts/`](pockettts/) module, the shared Kotlin helpers under [`common/`](common/README.md), and the conversion recipes ([README](https://github.com/geneing/PocketTTS-LiteRT/blob/2dba83888706fb52339767670a36ef22348aecd4/README.md#acknowledgements)). Its author added an int8 flow-LM, an NPU path for the Mimi decoder transformer on Tensor G5, and their own Pixel 10 measurements on CPU, GPU, and NPU ([results](https://github.com/geneing/PocketTTS-LiteRT/blob/2dba83888706fb52339767670a36ef22348aecd4/docs/RESULTS.md)).
- [dpm](https://github.com/OliverHenrichs/dpm) — a tool for dancers to map the patterns they know. Its video-anonymization module adapts this repository's EdgeTAM video tracker ([`edgetam-video/`](edgetam-video/)) and its conversion script to track several objects ([source](https://github.com/OliverHenrichs/dpm/blob/e7f800b0efe02b909ef2ca3f74179c6ff746625a/modules/video-anonymize/android/src/main/java/expo/modules/videoanonymize/EdgeTamTracker.kt)).
- [ImageSplitter](https://github.com/mozico-565/ImageSplitter) — an Android app that splits a photo into numbered parts for large prints. Its build downloads `real_esrgan_x4v3.tflite` from this repository's `v1` release, and its `AiUpscaler` runs the model to upscale images ([source](https://github.com/mozico-565/ImageSplitter/blob/98325b1b03788d0b102932336c181a7a9e4f4a13/app/build.gradle#L35-L50)).
