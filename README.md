# Indian Sign Language: Video to Sentence + Signer Emotion (multimodal fusion)

Upload a video (or use the camera) of someone signing in Indian Sign Language and get an English sentence
**together with the signer's facial emotion**:

**video → MediaPipe landmarks → split into signs at the pauses → recognise each word sign → language model → sentence**
**video → face detection → facial-emotion CNN (ResNet18) → emotion over time**
**both branches → fusion by time → `"I am happy." - said calmly.`**

The signer makes a short pause (hands still or lowered, about half a second) between signs.

Contents: [Status](#status) · [Quick start: commands](#quick-start-commands) ·
[Facial emotion + multimodal fusion: implementation process](#facial-emotion-recognition-and-multimodal-fusion-implementation-process) ·
[Sign branch details](#dataset) · [Project structure](#project-structure)

## Status

| Step | | Status |
|---|---|---|
| 1 | INCLUDE-50 data: splits, download, landmark extraction | done (`data/include_dataset.py`) |
| 2 | Word-sign classifier (TCN + BiGRU + attention pooling on landmarks) | done: **98.4% top-1** on the INCLUDE-50 test split |
| 3 | Splitting a video into signs at the rests (`utils/segmentation.py`, `recognizer.py`) | done, evaluated with `evaluate_sentences.py` |
| 4 | Words → sentence with a language model (`sentence_builder.py`): local Qwen2.5-1.5B by default, Claude optional | done |
| 5 | Web app: upload + camera (`app.py`, Gradio, runs in Colab) | done |
| 6 | Facial-emotion models: 3 ResNet18 runs on FER2013 / FER+ (`emotion_fer/`, trained in Colab) | done: best = FER+ soft weights, **83.1%** PrivateTest accuracy, 74.8% macro-F1 |
| 7 | Multimodal fusion: signs + sentence + signer emotion (`emotion_recognizer.py`, `fusion.py`) | done, checked end to end on a demo video |
| 8 | Emotion toggle in the web app, paper figures and tables (`make_plots.py`, `plot_fusion.py`) | done |

## Quick start: commands

Run everything from the project folder. In every new terminal, first activate the environment:

```
venv\Scripts\activate
pip install -r requirements.txt          # only if a module is missing
```

**Full project (sign sentence + emotion)**

| What | Command |
|---|---|
| One video, command line | `python fusion.py --video outputs\include50\demo_videos\I_happy.mp4` |
| Same, sentences with Claude (fast, needs `ANTHROPIC_API_KEY`) | `python fusion.py --video my.mp4 --sentence claude` |
| Web app (tick *"Also read the signer's facial emotion"*) | `python app.py`  or double-click `run_app.bat` |
| Timeline figure for one video (saved in `figures_fusion\`) | `python plot_fusion.py --video my.mp4` |
| Emotion only, on a video | `python emotion_recognizer.py my.mp4` |

**Emotion part on its own** (`emotion_fer\` folder)

| What | Command |
|---|---|
| Test a photo (OpenCV face detection + sentence) | `cd emotion_fer` then `python predict.py photo.jpg` |
| Live webcam (press `q` to quit) | `python predict.py --webcam` |
| Print the 3-model comparison table, pick the best | `python compare.py` |
| Make the paper figures and LaTeX/CSV tables | `python make_plots.py` (output in `emotion_fer\figures\`) |
| Re-train (use the Colab notebook, hours on CPU) | `python train.py --mode all` |

On a CPU-only PC the local language model needs several minutes for the sentence step (the signs and
emotion take about 85 s). Use `--sentence claude`, a smaller `--llm`, or run the app on a Colab GPU.

## Dataset

[INCLUDE](https://zenodo.org/records/4010759) (AI4Bharat, CC BY-NC-SA 4.0): isolated ISL word signs,
263 words, about 4,300 videos. We start with **INCLUDE-50**, the official 50-word subset
(943 videos: 675 train / 77 val / 191 test), using the official split from the
[Hugging Face metadata](https://huggingface.co/datasets/ai4bharat/INCLUDE).

The videos of a subset are spread over all 44 Zenodo zips, so `data/include_dataset.py` reads each zip's
index and downloads only the wanted videos with HTTP range requests (INCLUDE-50: 12.5 GB instead of 57 GB),
verifying every file's CRC. It also fixes the metadata: duplicate rows are dropped and each video is
labelled by its folder (14 rows carry a wrong label).

## Landmark features

- **MediaPipe Tasks** (PoseLandmarker + HandLandmarker): 6 upper-body pose points and 21 points per hand.
  A hand the whole-frame detector misses is searched again in a full-resolution crop around its pose wrist
  (hands are small in 1920×1080 video). Optional face landmarks (`use_face`).
- **Shoulder-centred normalisation**, scaled by the video's median shoulder width
- **Hand shape**: each hand relative to its own wrist, scaled by hand size
- **Velocity and acceleration**: 810 features per frame
- **Augmentation** during training: mirroring, speed change, rotation/scale, noise, landmark dropout, time masking

## Running on Google Colab

All outputs go to Google Drive (`MyDrive/ISL_CSLTR/outputs`), so a disconnect loses nothing; every step can be re-run and skips finished work.

```python
import os
os.environ['ISL_OUTPUT_DIR'] = '/content/drive/MyDrive/ISL_CSLTR/outputs'
os.environ['ISL_INCLUDE_VIDEOS_DIR'] = '/content/include_videos'
!python data/include_dataset.py --subset 50        # splits + download + landmarks
!python train.py --subset 50                       # train + test the word classifier
```

`train.py` saves the best model (by validation accuracy) to `include50/checkpoints/best_classifier.pt`
and the test results (top-1/top-5 accuracy, per-word accuracy, most-confused pairs) to
`include50/evaluation_test.json`. `--eval_only` re-evaluates the saved model.

## Splitting a sentence into signs

Between signs the signer lowers both hands. Heights are in shoulder widths below the shoulder line
(INCLUDE clips rest at about 1.6 and sign at 0–0.9). A frame is a rest when both pose wrists are

- **fully down** (y > 1.5, the resting position), even if they are still moving: a signer who goes
  quickly from one sign to the next passes through the resting position in 1–2 frames at speed; or
- **partly down** (1.2 < y ≤ 1.5) **and still** (moving less than 0.15 shoulder widths per frame, averaged
  over 3 frames), so that signs which move low (e.g. "Fall") are not cut short.

Height is the main cue because many signs hold the hands still mid-sign. Rests shorter than 2 frames
don't split a sign, raised stretches shorter than 4 frames are ignored, and each sign keeps up to 3 frames
of the surrounding rest, like the training clips.

Results on 300 synthetic sentences of 2–5 INCLUDE-50 test clips (`evaluate_sentences.py`):

| Splitting | Word accuracy | Sentence exact | Sign count right |
|---|---|---|---|
| Height only, clips joined directly | 96.2% | 87.0% | 100% |
| Height + still everywhere, clips joined with a smooth 4-frame pause | 97.2% | 90.0% | 100% |
| True boundaries (upper limit) | 98.8% | 95.7% | 100% |

"Still everywhere" only worked because the smooth joins created an artificial still pause: on a real video
of three INCLUDE clips signed straight after each other it merged all three signs into one, while height only
(and the combined rule above) found all three. `evaluate_sentences.py --sweep` compares the rules on
sentences joined with and without a pause; the joins are direct by default.

## Signs to an English sentence

ISL has no articles, no "to be" and no tense endings, and its word order differs from English, so the
recognised signs go through a language model (`sentence_builder.py`) with a short instruction and a few
examples. A sign recognised with less than 60% confidence is passed as "Hat / Fall (unsure)" and the model
picks the option that fits the sentence.

| Backend | Model | Needs |
|---|---|---|
| `local` (default) | Qwen2.5-1.5B-Instruct via Hugging Face `transformers` | ~3 GB download once; free |
| `claude` | Claude Opus 5.5 via the Anthropic API (low effort, server-side refusal fallback) | `ANTHROPIC_API_KEY`, internet; billed per call |

If the model can't be used, the signs are joined into a plain sentence instead, so the app always answers.

```python
!python recognizer.py --video my_sentence.mp4                    # signs + sentence (local model)
!python recognizer.py --video my_sentence.mp4 --sentence claude  # with Claude
!python sentence_builder.py --words "Brother | Car | new"         # "My brother has a new car."
```

```python
!python evaluate_sentences.py --subset 50 --num 300   # synthetic sentences from test clips
!python recognizer.py --video my_sentence.mp4          # signs + times in a real video
```

`evaluate_sentences.py` joins 2–5 random test clips into a sentence, so the true words and boundaries are
known, and reports word accuracy (1 − WER), exact sentence match and how often the number of signs is right,
for the automatic splitting and for the true boundaries.

## Web app

```python
!python make_demo_videos.py     # once: demo videos from INCLUDE test clips (one-click examples in the app)
!pip install -q gradio
!python app.py --share          # prints a public https://....gradio.live link
```

Upload a video or record one with the webcam and press **Translate**. The app shows the English
sentence, a table of the recognised signs (time, confidence, other guesses) and which signs it was unsure
about. Videos are re-encoded to 30 fps MP4 with `ffmpeg` first, because browser webcam recordings (.webm)
often report a wrong frame rate or no frame count. Options: `--backend claude` (sentences with Claude),
`--llm <model>` (a different local language model), `--device cpu`.

Signing tips: whole upper body and both hands in view, good light, start with the hands down, lower both
hands for about half a second between signs, and use words from the INCLUDE-50 list (shown in the app).

## Facial emotion recognition and multimodal fusion: implementation process

The project has two branches that read the same video. Branch 1 (hands and pose) gives the sentence,
branch 2 (face) gives the emotion, and a fusion step merges them by time.

```
                      ┌─────────────── Sign video ───────────────┐
        BRANCH 1: HANDS + POSE                         BRANCH 2: FACE EMOTION
   MediaPipe landmarks → features                  sample ~5 frames/s → OpenCV finds the face
   split into signs at the rests                   crop, 48x48 gray → 112x112 → ResNet18
   TCN classifier → word + confidence              7 emotion probabilities (+ flip TTA)
   language model → "I am happy."                                  │
                      └────────────── FUSION (by time) ───────────┘
              each sign gets the emotion shown while it was signed;
              the overall emotion sets the tone:  "I am happy." - said calmly.
```

### Step 1: data
| | Source | Used for |
|---|---|---|
| FER2013 | Kaggle `deadskull7/fer2013` (`fer2013.csv`, 48x48 gray faces, 7 emotions) | images + original labels |
| FER+ | `microsoft/FERPlus` (`fer2013new.csv`: 10 crowd-workers' votes per image) | improved labels |

- Official splits: `Training` to train, `PublicTest` to choose the best epoch, `PrivateTest` evaluated **once** at the end.
- Class order (0-6): Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
- FER+ labels = **majority vote** (the emotion with most votes). Rows whose winner is *contempt*, *unknown* or *not-a-face*
  are dropped: 35,887 rows → 35,272 (train 28,224 / PublicTest 3,529 / PrivateTest 3,519). FER2013 keeps all 35,887
  (28,709 / 3,589 / 3,589). Rows line up one-to-one between the two files (`data_utils.py`).
- `download_data.py` fetches the FER+ labels from GitHub and FER2013 through the Kaggle API (needs `kaggle.json`).

### Step 2: pipeline shared by all three models (`config.py`, `data_utils.py`, `models.py`, `train.py`)
- **Input:** 48x48 grayscale, upscaled to 112x112 and copied to 3 channels, ImageNet normalisation.
- **Augmentation (training only):** random resized crop (scale 0.8-1.0), horizontal flip, rotation ±15°,
  brightness/contrast jitter (0.3), random erasing (p = 0.25).
- **Model:** ImageNet-pretrained **ResNet18**; the last layer is replaced by Dropout(0.3) + Linear(512 → 7).
- **Optimiser:** AdamW, backbone lr 1e-4, head lr 1e-3, weight decay 1e-2, cosine schedule over 20 epochs,
  label smoothing 0.1, batch size 128, seed 42, mixed precision (on the GPU).
- **Evaluation:** the best epoch is picked on PublicTest; the saved best checkpoint is then scored on PrivateTest
  once, with **flip test-time augmentation** (average of the image and its mirror). Metrics: accuracy, per-class F1,
  macro-F1, confusion matrix (computed with numpy, `train.py`).

### Step 3: the three experiments
| Run | Labels | Class weights |
|---|---|---|
| `fer2013` | original FER2013 | none |
| `ferplus` | FER+ | **full** inverse frequency, `N / (K · n_c)` (Disgust weight 17.1) |
| `ferplus_soft` | FER+ | **softened**: `sqrt(full)` clipped to 0.5-3.0 (Disgust weight 3.0) |

Disgust has only 236 of 28,224 FER+ training images, so full weights push the model to over-predict it.
The softened weights were added to reduce that.

### Step 4: training (Colab)
Training ran on a Colab T4 GPU with `colab/Emotion_FER_Training.ipynb` (about 30-60 min for all three).
The notebook mounts Drive, gets the project (`colab/emotion_fer.zip` or `MyDrive/emotion_fer`), downloads the data,
trains all three models, prints the comparison table, makes the figures and saves everything to
`MyDrive/emotion_fer_trained/`. The trained files are copied into `emotion_fer/checkpoints/` (`.pt`) and
`emotion_fer/results/` (`.json`, `best.json`).

### Step 5: results (single run each, PrivateTest, flip TTA)
| | FER2013 | FER+ full weights | FER+ soft weights |
|---|---|---|---|
| Best PublicTest accuracy | 68.38% | 75.21% | **83.03%** |
| PrivateTest accuracy | 69.30% | 75.13% | **83.09%** |
| PrivateTest macro-F1 | 67.96% | 65.67% | **74.83%** |
| Disgust F1 | 70.8 | 11.5 | 52.8 |
| Disgust predicted / true | 41 / 55 | **284 / 28** | 25 / 28 |

- **Best model: FER+ with soft weights** (`compare.py` picks by macro-F1, because accuracy hides an over-predicted
  rare class: full weights score higher accuracy than FER2013 but lower macro-F1).
- **FER2013 and FER+ scores are not directly comparable:** the labels differ (FER+ relabels the same images by crowd
  majority vote and removes ambiguous / non-face rows, so its test set is cleaner). Choosing among models with PrivateTest
  is also a mild optimistic bias, and every number is from one training run, so differences of about a point are not significant.
- The full-weight model's training is unstable early on (about 34% accuracy in epoch 1) because of the 17x Disgust weight;
  the soft model trains smoothly (`fig3_training_curves`).

### Step 6: photo testing (`emotion_fer/predict.py`, `sentence.py`)
OpenCV's Haar cascade (`data/haarcascade_frontalface_default.xml`) finds the faces. Each face is cropped, reduced to
48x48 (the training resolution), classified with the best model plus flip TTA, drawn on the photo and described in a sentence:
*"The person clearly looks happy with a cheerful, smiling expression (91% confidence)."* The wording hedges when the
model is unsure, and covers several faces and "no face found".

### Step 7: emotion over a video (`emotion_recognizer.py`)
A self-contained copy of the inference code (the `emotion_fer` folder uses file names that clash with this project's
`config.py` and `models/`, so only its checkpoint is loaded). It samples about 5 frames per second, takes the **largest
face** as the signer, classifies it and returns a timeline of emotion probabilities (frames without a face are `None`).

### Step 8: fusion (`fusion.py`)
This is **late fusion by timing**: the two branches run independently and are merged at the end.
1. `SignRecognizer` gives the signs with start/end frames; `SentenceBuilder` makes the sentence.
2. `EmotionRecognizer` gives the emotion timeline.
3. **Per sign:** the mean emotion probabilities over the frames between the sign's start and end.
4. **Overall:** the mean over the whole signing period (first sign start to last sign end).
5. **Tone:** the overall emotion sets how the sentence is presented, e.g. Happy → `!` and "said happily";
   Sad → "said sadly"; Neutral → "said calmly". Below 40% confidence the sentence stays plain ("emotion unclear");
   if no face is found it says so.

Real run on the demo video `I_happy.mp4` (CPU):
```
 0.0- 1.4s  I      93%   face: Neutral 74%
 2.1- 3.9s  happy  97%   face: Neutral 48%
Sentence:  I am happy.
Emotion:   Neutral (62%)   [face found in 22/22 sampled frames]
Final:     "I am happy." - said calmly.
```
The signer's face really is neutral in this clip, so "calmly" is the correct reading of the face, not a fusion error.

### Step 9: web app (`app.py`)
The Gradio app has the checkbox **"Also read the signer's facial emotion"**. When it is on (and the emotion model is in
`emotion_fer/checkpoints/`), the result shows a *Signer emotion + sentence* card and each sign row shows the face emotion
during that sign. Without the emotion model the app still translates and shows a note.

### Step 10: paper figures (`emotion_fer/make_plots.py`, `plot_fusion.py`)
Figures are saved as 300-dpi PNG plus vector PDF in `emotion_fer/figures/` (colour-blind-safe palette, hatch patterns
so they also read in grayscale): `fig1` class distribution (needs `fer2013.csv`, so make it in Colab), `fig2` class weights,
`fig3` training curves, `fig4` metric comparison, `fig5` per-class F1, `fig6` confusion matrices, `fig7` prediction bias,
plus `table_main` and `table_per_class_f1` as CSV and LaTeX. `plot_fusion.py` draws signs and emotion probabilities on
one time axis for a video.

### Limitations
- Sign languages use the face for **grammar** (eyebrows for questions, mouth shapes), so some facial movement is not
  emotion; the FER models were trained on emotion photos. Averaging over the signing period reduces, but does not remove, this.
- The fusion has been checked end to end on one demo clip, and the demo clips have neutral faces. A fair fusion evaluation
  needs clips where the signer clearly shows an emotion.
- Haar-cascade face detection works for frontal faces and can miss turned or small faces.
- Emotion results are from a single training run per model.

## Run the app on your own computer (Windows, one command)

Training runs on Colab; the finished app runs fine on a laptop CPU. Once, download these files from Google
Drive (`MyDrive/ISL_CSLTR/outputs/include50/`) into the project folder:

| From Drive | To (project folder) |
|---|---|
| `include50/checkpoints/best_classifier.pt` | `outputs/include50/checkpoints/best_classifier.pt` |
| `include50/labels.json` | `outputs/include50/labels.json` |
| `include50/demo_videos/*.mp4` (optional, one-click examples) | `outputs/include50/demo_videos/` |

Then double-click **`run_app.bat`** (or run it in a terminal). It installs the packages on the first run and
opens the app at http://localhost:7860; close the window to stop it. Webcam recording works in the browser.
`run_app.bat --backend claude` uses Claude for the sentences (set `ANTHROPIC_API_KEY` first);
`run_app.bat --llm Qwen/Qwen2.5-0.5B-Instruct` uses a smaller, faster local language model.

## Running locally

```bash
python -m venv venv
venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python data/include_dataset.py --subset 50
python train.py --subset 50
python test.py                   # unit tests
```

| Variable | Default | Meaning |
|---|---|---|
| `ISL_OUTPUT_DIR` | `outputs/` | features, checkpoints, logs |
| `ISL_INCLUDE_VIDEOS_DIR` | `dataset/INCLUDE` | downloaded INCLUDE videos |
| `ISL_MEDIAPIPE_MODELS_DIR` | `mediapipe_models/` | MediaPipe `.task` files (auto-downloaded) |
| `ISL_HAND_CROP` | `1` | `0` turns the hand-crop retry off |

## Project Structure

```
├── config.py                 # All settings and paths
├── train.py                  # Train + evaluate the word-sign classifier
├── app.py                    # Web app (Gradio): upload / webcam -> sentence
├── make_demo_videos.py       # Demo sentence videos from INCLUDE test clips
├── recognizer.py             # Video / landmarks -> signs -> words (-> sentence)
├── sentence_builder.py       # Signs -> English sentence (local LLM or Claude)
├── evaluate_sentences.py     # Splitting + recognition on synthetic sentences
├── emotion_recognizer.py     # Signer's facial emotion over a video (uses emotion_fer/ checkpoint)
├── fusion.py                 # Multimodal fusion: signs + sentence + emotion  (python fusion.py --video ...)
├── plot_fusion.py            # Paper figure: signs and emotion probabilities on one time axis
├── emotion_fer/              # Facial-emotion project (FER2013 vs FER+), self-contained
│   ├── config.py, data_utils.py, models.py   # settings, data/labels/augmentation, ResNet18
│   ├── download_data.py      # FER+ labels (GitHub) + FER2013 (Kaggle)
│   ├── train.py, compare.py  # train the 3 models, comparison table + best model
│   ├── predict.py, sentence.py  # photo / webcam test, emotion sentences
│   ├── make_plots.py         # paper figures + LaTeX/CSV tables
│   ├── checkpoints/, results/, figures/, data/  # trained .pt, metrics .json, plots, label files
├── colab/
│   ├── Emotion_FER_Training.ipynb  # train all 3 emotion models on a Colab GPU
│   ├── emotion_fer.zip             # project code to upload to Colab
│   └── ISL_Sign_to_Sentence.ipynb  # sign branch on Colab
├── run_ablation.py           # Paper: 6 classifier variants x seeds -> ablation table
├── classifier_report.py      # Paper: per-word metrics, bootstrap CI, confusion matrix, latency
├── evaluate_english.py       # Paper: BLEU / ROUGE-L of English sentences vs data/english_references.json
├── evaluate_real_videos.py   # Paper: evaluation on real continuous signing videos (needs manifest.json)
├── paper/                    # ieee_paper.tex (IEEEtran, current) and paper.tex (earlier draft)
├── AUDIT.md                  # Project audit and paper-readiness checklist
├── test.py                   # Unit tests (on Windows: set PYTHONIOENCODING=utf-8 first)
├── data/
│   ├── english_references.json  # 39 gloss sequences with 2 English references each
│   ├── include_dataset.py    # INCLUDE splits, selective download, landmark extraction
│   ├── feature_extraction.py # MediaPipe Tasks landmark extraction (+ hand-crop retry)
│   ├── preprocessing.py      # Normalisation, derived features, augmentation, batch extraction
│   └── sign_dataset.py       # PyTorch dataset of sign clips (on-the-fly augmentation)
├── models/
│   ├── tcn.py                # Temporal Convolutional Network
│   └── sign_classifier.py    # TCN -> BiGRU -> attention pooling -> word
└── utils/
    ├── segmentation.py       # Split a sequence into signs at the rests
    └── training_utils.py     # Checkpointing, logging, schedulers
```

## Background: why not continuous sentences (ISL-CSLTR)?

The project first trained a continuous sentence model (TCN-BiGRU + CTC, then gloss → English) on
ISL-CSLTR: 100 sentences, about 5 videos each. The best result was 25% exact sentence match on unseen
recordings; the model overfitted because there are too few videos per sentence. Recognising one sign at a
time from a dataset with many videos per word is far more reliable, so the project moved to INCLUDE.
That code was removed; its results are kept in Google Drive.

## License

Code for educational purposes. INCLUDE is distributed by AI4Bharat under CC BY-NC-SA 4.0 (non-commercial).

## Acknowledgments

- INCLUDE dataset (Sridhar et al., AI4Bharat, ACM Multimedia 2020)
- MediaPipe by Google
- PyTorch
- FER2013 (Goodfellow et al., 2013) and FER+ (Barsoum et al., Microsoft, 2016) for facial emotion
