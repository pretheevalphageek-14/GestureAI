# GestureAI Pretrained Model Verification Report

## PART 1 — Sanket ISL Transformer (`v0.4.0`)

| Check | Status | Evidence |
|---|---|---|
| Checkpoint availability (`transformer-frame-step6-seed2.pt`) | **BLOCKED** | Checked `models/pretrained/isl_sanket/` (not present) and `https://github.com/aashoday/sanket` (`api.github.com/repos/aashoday/sanket/releases` lists only `v0.1.0`, `v0.2.0`, `v0.3.0`; `v0.4.0/transformer-frame-step6-seed2.pt` and `.zip` return `HTTP/1.1 404 Not Found`). |
| SHA-256 verification against `expected_sha256` (`2109ffc69c0c33a18360d094ebd3b03686a907d24f3f0d58040879c6ba2648e7`) | **BLOCKED** | Cannot run on real weights until `transformer-frame-step6-seed2.pt` is available. Loader enforces `verify_sha256` + `torch.load(..., weights_only=True)`. |
| Real checkpoint load (`262` outputs matching `labels.json`) & upstream preprocessing parity | **BLOCKED** | `test_real_sanket_checkpoint_loads_and_matches_golden` is skip-guarded (`@unittest.skipUnless`) and skips when `.pt` is absent. Synthetic `SignTransformer` + shoulder normalization (`normalize_sanket_sequence`) verified in `tests/test_sanket_isl.py`. |

---

## PART 2 — ISL-Vision A–Z Alphabet Model (`models/pretrained/isl/`)

| Check | Status | Evidence |
|---|---|---|
| Artifact presence (`isl_vision_alphabet.keras`, `isl_vision_scaler.pkl`) | **PASS** | `isl_vision_alphabet.keras` (`941,935` bytes), `isl_vision_scaler.pkl` (`6,063` bytes). |
| `isl_vision_alphabet.keras` SHA-256 verification | **PASS** | `0b773afa84fbe1163629463fb03226d72ca5b46b842245a1eeb9359e9bcc8c18` matches `models/pretrained/isl/model_metadata.json`. |
| `isl_vision_scaler.pkl` SHA-256 verification | **PASS** | `38e36a37048bb305ada6b5b4591506adfb1484f73d9f2781274073b4097f1c58` matches `models/pretrained/isl/model_metadata.json`. |
| App loader (`ISLVisionModel.load()`) & shape check | **PASS** | Loaded cleanly with TensorFlow `2.19.0`: `STATUS: LOADED`, `input_shape=(None, 127)`, `output_shape=(None, 26)`. |
| Live A–Z camera test (10 attempts per letter A–Z) | **FAIL (Partial / Aborted)** | Live run (`scripts/test_isl_az_camera.py`): `A` (10/10 attempts) predicted `O` (`conf=0.997–1.000`, `40.99–47.42 ms`, `0/10` correct); `B` (`1` attempt) predicted `O` (`conf=1.000`, `41.43 ms`, `0/1` correct). User aborted at `B #02`. `C–Z`: **NOT TESTED**. |
