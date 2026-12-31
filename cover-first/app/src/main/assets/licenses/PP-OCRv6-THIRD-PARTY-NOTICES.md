PP-OCRv6 Small LiteRT — third-party notices

Models and recognition dictionary
---------------------------------
The four FP32 LiteRT graphs are converted derivatives of the official
PaddlePaddle PP-OCRv6 Small model artifacts. The official pinned model cards
license those artifacts under Apache License 2.0.

Detection source:
  PaddlePaddle/PP-OCRv6_small_det_safetensors
  revision eae2ee920a39fb3087637d3dbb58df1896ec1f24
  https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_safetensors/tree/eae2ee920a39fb3087637d3dbb58df1896ec1f24
Recognition source:
  PaddlePaddle/PP-OCRv6_small_rec_safetensors
  revision fe049fb103f57443fe8840c54ed06b702f3c1de5
  https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors/tree/fe049fb103f57443fe8840c54ed06b702f3c1de5

The 18,710-entry characters.json is extracted without token changes from the
recognition model's preprocessor_config.json. Index 0 is the existing blank
symbol, and the final entry is the existing space. No extra token is added.

Modifications in this distribution: static DET 640x640 and REC 48x320/640/960
input graphs; tensor-only outputs; exact graph rewrites for transposed
convolutions, attention layout, spatial reductions, hard sigmoid and clamp;
and Google LiteRT Torch export. No retraining or substitution of the pretrained
weights is performed; the original token order is preserved. These are converted
community artifacts, not an official
PaddlePaddle or Google release. The model card states the validation scope and
known source-model quality limitations.

Transformers implementation and adapted model-forward code
----------------------------------------------------------
Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team. All rights reserved.
Copyright 2018- The Hugging Face team. All rights reserved.

Licensed under the Apache License, Version 2.0. See TRANSFORMERS-LICENSE.
Source: Hugging Face Transformers 5.17.0,
commit 856157a2f3e9594954310df18fdccc31ffddebe9.
https://github.com/huggingface/transformers/tree/856157a2f3e9594954310df18fdccc31ffddebe9

Relevant model sources are the pp_ocrv6_small_det, pp_ocrv6_small_rec and
pp_lcnet_v4 modules. Source-derived forward adaptations are modified to
preserve inference math while removing unsupported graph layouts. Full
Transformers package/runtime sources are dependencies rather than vendored
binaries in this model distribution.

PaddleX crop and reading-order adaptations
-----------------------------------------
Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0. See PADDLEX-LICENSE.
Source: PaddlePaddle/PaddleX,
commit ffb64904d23708863ff5b8da312a5cbd52a7f462.
https://github.com/PaddlePaddle/PaddleX/tree/ffb64904d23708863ff5b8da312a5cbd52a7f462/paddlex/inference/pipelines/components/common

The perspective-crop and text-box reading-order helpers are adapted for a
standalone fixed-shape OCR pipeline, with explicit validation of their inputs.
Relevant source files are crop_image_regions.py and sort_boxes.py.

Dependency scope
----------------
The model distribution does not include Android APKs, Android SDK binaries,
Qualcomm/QAIRT/QNN libraries, shared libraries, Python wheels or font files.
Runtime/converter packages are separately installed dependencies with their
own licenses. This notice does not grant rights to their excluded binaries.

First-party conversion and wrapper code
---------------------------------------
The first-party conversion and wrapper code supplied with this release is
released under the Apache License, Version 2.0; see LICENSE. The zero-stuff
transposed-convolution rewrite builds on the author's earlier LiteRT-Models
conversion work. This statement licenses the current first-party release; it
does not assert that the earlier toolkit had a separately published Apache
license. Applicable third-party notices above and below remain in force.

PyTorch uint8 bilinear resize adaptation
---------------------------------------
The portable resize implementation adapts the PyTorch uint8 bilinear resize
algorithm used by the pinned official preprocessing stack. Its applicable
copyright notices, redistribution conditions and disclaimer are reproduced
in full in PYTORCH-LICENSE. This portion retains those terms; it is not
relicensed as Apache-only.

Source: PyTorch 2.13.0, commit cf30153c4c131c8164ee7798e5022d810682e2cb,
aten/src/ATen/native/cpu/UpSampleKernel.cpp. The adaptation expresses the same
coefficient, fixed-point rounding and boundary rules in the portable example
language.
https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cpu/UpSampleKernel.cpp
https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/LICENSE
