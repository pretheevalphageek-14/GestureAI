ISL-Vision A–Z checkpoint
========================

Official source: https://github.com/RecursiveByte/ISL-Vision
Pinned source commit: 19adb570d188a43ecac5b88d9291cc4ce6a1195b
Upstream README license declaration: MIT

The Keras model and matching StandardScaler are copied from the upstream
backend/models directory. Their SHA-256 digests and the input/output contract
are recorded in model_metadata.json and checked before loading.

Upstream code uses a 127-value input (not the 126 stated in its README model
details): a two-hand flag followed by two 21-landmark x/y/z slots. The
upstream feature extractor sorts detected hands Left then Right, fills absent
landmark slots with -1, applies its saved StandardScaler, and maps output
indices 0..25 to A..Z. The classifier is a Sequential FFNN: Dense(256, ReLU),
Dropout(0.3), Dense(128, ReLU), Dropout(0.3), Dense(64, ReLU), Dense(26,
softmax).

The checkpoint is tracked in this repository under models/pretrained/isl.
