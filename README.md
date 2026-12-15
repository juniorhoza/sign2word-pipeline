# Sign to Speech: model training

This README covers the machine learning side of Sign to Speech, a hobby website that
watches your webcam, recognizes American Sign Language (ASL), and speaks it aloud.

There are two models:

| Model | Recognizes | Input | Network | Result |
|---|---|---|---|---|
| **Fingerspelling** | 36 static signs: digits 0-9 and letters A-Z | One frame, one hand (63 numbers) | Dense neural network | 75% on a person it never saw |
| **Words** | 100 common ASL words (WLASL100) | 30 frames, body + both hands (30 x 151 numbers) | Dense + LSTM sequence model | 53% top-1, 80% top-5 |

Both models are trained in Python with TensorFlow/Keras and exported to TensorFlow.js,
so they run entirely in the browser. No backend server is needed.

---

## 1. The core idea: train on landmarks, not pixels

We never train on raw images. Instead, **MediaPipe** finds the hand (and body) in each
image or video frame and returns key points ("landmarks"), for example the 21 points of a
hand: wrist, knuckles and fingertips. The model learns from those coordinates.

Why this works well for a hobby project:

- **Small data is enough.** A few thousand samples train a good model, where a CNN on
  pixels would need far more.
- **Tiny, fast models.** The letter model is about 75 KB and runs in real time in a browser.
- **Robust to the background.** Lighting, skin tone, clothes and the room behind you
  matter much less, because the model only sees point positions.
- **Same pipeline in training and live.** The website runs the same MediaPipe models on the
  webcam and applies the exact same normalization before calling the model.

---

## 2. Datasets

### Used

| Dataset | Used for | Contents | Link |
|---|---|---|---|
| ASL hand sign images (digits + letters) | Fingerspelling model | 36 signs (0-9, A-Z), about 70 images per sign, 2,515 images from 5 people. Files are named `hand{1-5}_{sign}_{bot\|left\|right}_seg_{n}_cropped.jpeg`. | _TODO: add the dataset link_ |
| WLASL videos (Kaggle copy) | Words model | Short videos of isolated word signs. We use WLASL100, the 100 most common words, about 2,000 videos (roughly 20 per word). | https://www.kaggle.com/datasets/waseemnagahhenes/sign-language-dataset-wlasl-videos |

Notes on the letter dataset:

- Our download contained every image twice (in `asl_dataset/x` and `x`).
  `prepare_data.py` skips exact duplicate files (by MD5), and `train.py` removes identical
  landmark rows, so the same image can't end up in both training and test.
- MediaPipe found a hand in about 99% of the images.

### Tried and rejected

| Dataset | Why we didn't use it |
|---|---|
| [Kaggle: jeyasrisenthil/hand-signs-asl-hand-sign-data](https://www.kaggle.com/datasets/jeyasrisenthil/hand-signs-asl-hand-sign-data) | The MediaPipe dots and skeleton lines are already drawn onto every photo, which confuses the hand detector. Only 119 of 900 images gave a hand, and 5 signs got no detections at all. |
| [MS-ASL](https://www.microsoft.com/en-us/research/project/ms-asl/) (Microsoft) | It is only a list of YouTube links with timestamps, not videos. Many links are dead and YouTube rate-limited the downloads. The scripts still exist (`msasl_download.py`, `msasl_extract.py`) if you want to try again. License: C-UDA (fine for personal and research use). |
| [Mendeley 37p5dgwsk4](https://data.mendeley.com/datasets/37p5dgwsk4/1) | Letters A-Z only, no digits. Not evaluated. |

---

## 3. Technologies, tools and models

### Python (training)

| Tool | What it does here |
|---|---|
| **Python 3** | Runs all the data and training scripts |
| **MediaPipe** (Tasks API, `mediapipe` 1.x) | Finds landmarks. We use the Tasks API (`mediapipe.tasks.python.vision`), not the old `mp.solutions` |
| **OpenCV** (`opencv-python`) | Reads images and videos, crops, pads, mirrors and boosts contrast for retries |
| **NumPy** | Landmark arrays and feature math |
| **TensorFlow / Keras** | Builds and trains both networks |
| **yt-dlp** | Downloads MS-ASL YouTube videos (MS-ASL path only) |

### Pretrained models we rely on (from Google MediaPipe)

| Model | File | Used in |
|---|---|---|
| **Hand Landmarker** | `hand_landmarker.task` (~7.5 MB) | Both models: 21 3D points per hand |
| **Pose Landmarker (lite)** | `pose_landmarker_lite.task` (~5.5 MB) | Words model: body points (shoulders, elbows, wrists, face) |

`prepare_data.py` downloads `hand_landmarker.task` automatically on first run.

### Models we trained

| Model | Architecture | Output files |
|---|---|---|
| Fingerspelling | 63 → Dense 128 → Dense 64 → 36 (softmax), dropout 0.3 | `model/tfjs/model.json`, `weights.bin`, `labels.json`, `normalize.js`, plus `model/sign_model.keras` |
| Words | 30 × 151 → Dense 128 (per frame) → LSTM 128 → 100 (softmax) | `word_model/tfjs/model.json`, `weights.bin`, `labels.json`, plus `word_model.keras` |

### Browser (where the models run)

| Tool | What it does here |
|---|---|
| **Next.js** + **Tailwind CSS** | The website, built as a static export |
| **MediaPipe Tasks Vision** (`@mediapipe/tasks-vision`) | The same Hand and Pose Landmarkers, live on the webcam (WASM) |
| **TensorFlow.js** (`@tensorflow/tfjs`) | Loads and runs the exported models |
| **Web Speech API** (`speechSynthesis`) | Speaks the recognized text aloud |

The TensorFlow.js export is written by our own scripts (no `tensorflowjs` package needed).
Both exports were checked in TensorFlow.js 4 and match Keras (max difference about 7e-7).

---

## 4. Fingerspelling model (letters and digits)

### Pipeline

```
images ──► prepare_data.py ──► landmarks.csv ──► train.py ──► model/tfjs/ ──► website public/model/
             (MediaPipe hands)     (63 features)     (Keras)
```

Alternative data source: `record_signs.py` records your own hand from the webcam and
builds the same `landmarks.csv`.

### Step 1: extract landmarks (`prepare_data.py`)

1. Walks the dataset. Each image's label is the name of its folder.
2. Runs MediaPipe Hand Landmarker. If no hand is found it retries with a white or black
   border, lower confidence, more contrast, a larger size and a mirrored copy.
3. **Normalizes** the 21 points (x, y, z) so they don't depend on where the hand is or how
   big it is:
   - subtract the wrist point, so the wrist is at (0, 0, 0)
   - divide by the largest 2D distance from the wrist, so the hand has size 1
4. Adds a mirrored copy of every sample so it works for left and right hands.
5. Writes `landmarks.csv` (label + 63 features), `labels.json`, `summary.json`,
   `skipped.csv` and `skipped_preview.jpg` (thumbnails of images with no hand found).

The website must use this exact normalization. The JavaScript copy is `normalize.js`
(and `src/lib/normalize.ts` in the site).

### Step 2: train (`train.py`)

1. Removes duplicate rows.
2. **Splits by person, not by image.** Files named `hand3_...` are grouped by hand, so the
   test set is a person the model never saw. This gives an honest score.
3. Trains the dense network with augmentation (small rotations and jitter of the points)
   and early stopping.
4. Writes `report.json` with test accuracy, per-sign accuracy and the most common mix-ups.
5. Retrains on **all** the data for the exported model (`--no-final` to skip).
6. Exports to TensorFlow.js.

### Results

- **75.3% test accuracy** on an unseen person (best epoch 91, 2,501 unique samples).
- Perfect or near-perfect: 1, 3, 4, 5, 9, A, B, D, E, I, K, L, P, X, Y.
- Most mistakes are between signs that look almost the same in ASL:
  V ↔ 2, S ↔ T, W ↔ 6, U ↔ R, H → G, M → E, O ↔ 0.
- The website has a **Letters / Numbers / Both** switch so you can rule out these look-alikes.
- J and Z involve motion in ASL, so a single frame can only approximate them.

Recording around 100 samples of your own hand per sign with `record_signs.py` and
retraining is the fastest way to improve accuracy for yourself.

### Commands

```bash
pip install mediapipe opencv-python numpy tensorflow

python prepare_data.py --data ./asl_data --out ./prepared
python train.py --data prepared/landmarks.csv --out model

# copy into the website
cp model/tfjs/model.json model/tfjs/weights.bin model/tfjs/labels.json website/sign-to-speech/public/model/
```

Optional, your own recordings:

```bash
python record_signs.py record    # press 0-9 / a-z to pick a sign, SPACE records 50 samples
python record_signs.py build     # writes prepared/landmarks.csv
```

Useful flags: `prepare_data.py --workers 4 --no-mirror --limit 20`,
`train.py --epochs 300 --augment 4 --keep-split --no-final`.

---

## 5. Words model (whole signs with motion)

### Pipeline

```
WLASL videos ──► wlasl_extract.py ──► clips/*.npz + index.csv ──► train_words.py ──► word_model/tfjs/ ──► public/word-model/
                  (pose + 2 hands)       (raw landmarks)            (features + LSTM)
```

### Step 1: extract landmarks (`wlasl_extract.py`)

- Detects the dataset layout itself: either `WLASL_v0.3.json` + `<video_id>.mp4`
  (uses the official word order, split and frame ranges) or one folder per word
  (takes the most common words, random split).
- Runs Pose Landmarker (lite) and Hand Landmarker (2 hands) on every frame in video mode,
  cropping to the signer.
- Saves the raw landmarks per clip to `clips/*.npz` plus an `index.csv`.

For MS-ASL the equivalent is `msasl_download.py` (yt-dlp) and `msasl_extract.py`, which
cut each sign by its start and end time plus 0.5 s either side.

### Step 2: features (`word_features.py`)

Each frame becomes **151 numbers**:

- a "body found" flag
- 9 pose points (shoulders, elbows, wrists, face), relative to the middle of the shoulders
  and scaled by shoulder width
- two hand slots. Each hand is assigned to the left or right slot by the nearest pose wrist.
  Each slot is a "hand found" flag, the wrist position, and the 63-number hand shape
  (same normalization as the letter model)

The website has an exact TypeScript copy in `src/lib/wordFeatures.ts`, checked to give
identical numbers. **Change both together.**

### Step 3: train (`train_words.py`)

1. Resamples every clip to 30 frames.
2. Model: Dense 128 on each frame, then an LSTM 128 that reads the frames in order, then
   softmax over the words. The LSTM is what lets it learn movement.
3. Augmentation every epoch: mirroring (left-handed signers), small rotations, faster or
   slower signing, starting or ending a bit early or late, and randomly dropped hands.
4. Uses the dataset's own train / val / test split, where test signers are new people.
5. Drops words with too few clips (`--min-clips 5`) and clips where hands or body are
   barely seen (`--min-hand 0.3`, `--min-pose 0.5`).
6. Reports top-1 and top-5 accuracy in `report.json`, retrains on all clips, exports to
   TensorFlow.js.

### Results

- **WLASL100: 53% top-1, 80% top-5** on unseen signers.
- For comparison, published WLASL100 results with pose-based models are roughly in the
  50-70% range, with about 20 videos per word.
- A larger vocabulary is possible with `--words 200` (or up to `--words 2000` for the full
  WLASL), at the cost of lower accuracy per word.

### Commands

```bash
pip install mediapipe opencv-python numpy tensorflow

python wlasl_extract.py --wlasl path/to/wlasl --out wlasl_landmarks --limit 20   # quick test
python wlasl_extract.py --wlasl path/to/wlasl --out wlasl_landmarks              # WLASL100
python train_words.py --data wlasl_landmarks --out word_model

cp word_model/tfjs/model.json word_model/tfjs/weights.bin word_model/tfjs/labels.json website/sign-to-speech/public/word-model/
```

On the website, the words segmenter starts a sign when your hands move and ends it after a
0.5 s pause or when your hands drop (4 s maximum), then runs the model on that clip.

---

## 6. File map

```
scripts/
  prepare_data.py      images -> normalized hand landmarks (landmarks.csv)
  record_signs.py      record your own signs from the webcam (backup data source)
  train.py             train + export the fingerspelling model
  words/
    wlasl_extract.py   WLASL videos -> pose + hand landmarks per clip
    msasl_download.py  download MS-ASL YouTube videos (yt-dlp)
    msasl_extract.py   MS-ASL videos -> landmarks per clip
    word_features.py   151 features per frame (mirrored in wordFeatures.ts)
    train_words.py     train + export the words model
    README.md          detailed words-mode instructions
model/
  sign_model.keras     trained fingerspelling model (Keras)
  report.json          accuracy, per-sign scores, mix-ups
  tfjs/                model.json, weights.bin, labels.json, normalize.js
```

## 7. Tips and gotchas

- **Multiprocessing:** the scripts use the `spawn` start method. Forking after MediaPipe has
  started makes workers hang.
- **Linux servers / containers:** MediaPipe needs `libegl1` and `libgles2` installed.
- **Keep Python and browser in sync:** if you change the normalization or the word features,
  update `normalize.ts` / `wordFeatures.ts` too, or the live predictions will be wrong.
- **Honest testing:** always test on people who aren't in the training data. A random
  image split scores much higher but doesn't reflect real use.
- **Licenses:** check each dataset's license before sharing a trained model publicly.
  MS-ASL and WLASL are both released under the Computational Use of Data Agreement (C-UDA),
  which is fine for personal and research projects.
