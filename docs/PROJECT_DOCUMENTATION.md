# ISL Sign-to-Sentence + Signer Emotion — Complete Project Documentation

> Indian Sign Language (ISL) video → English sentence **and** the signer's facial emotion.
> This document explains the datasets, every stage of the work, how each part works internally and externally,
> why each technology was chosen over the alternatives, and shows real sample inputs and outputs.
> All numbers come from files in this repository (`results/`, `emotion_fer/results/`, `outputs/include50/`);
> all sample images in `docs/images/` were produced by running the actual code on the demo videos.

**Contents**
1. [What the system does](#1-what-the-system-does)
2. [System architecture](#2-system-architecture)
3. [Datasets](#3-datasets)
4. [Stage-by-stage: what was done, how it works, why it was chosen](#4-stage-by-stage)
5. [How the pieces work together (internal and external view)](#5-internal-and-external-working)
6. [Sample input and output](#6-sample-input-and-output)
7. [Results summary](#7-results-summary)
8. [Limitations and honest caveats](#8-limitations-and-honest-caveats)
9. [How to run it](#9-how-to-run-it)
10. [Repository map](#10-repository-map)
11. [Glossary](#11-glossary)

---

## 1. What the system does

A person signs a short sentence in ISL, one word-sign at a time, pausing (hands down, ~0.5 s) between signs.
The user uploads that video (or records it with a webcam) in a web app. The system returns:

| Output | Example |
|---|---|
| Each recognised sign, with time span and confidence | `Brother 87% (0.0–2.6 s)`, `Car 94%`, `new 96%` |
| A grammatical English sentence | `My brother has a new car.` |
| The signer's facial emotion (overall and per sign) | `Neutral (63%)` |
| A final line combining both | `"My brother has a new car." - said calmly.` |

**Scope (important):** the vocabulary is the **50 words of INCLUDE-50**. The system is a *lightweight pipeline built
from isolated-sign data*, not a general sign-language translator.

---

## 2. System architecture

Two independent branches read the **same video**; their outputs are merged by **time** (late fusion).

![Workflow](images/workflow.png)

```mermaid
flowchart TB
    V([Input video<br/>upload or webcam]) --> FF[ffmpeg: re-encode to 30 fps MP4<br/>app.py]
    FF --> S1 & F1

    subgraph SIGN[Branch 1 - Sign branch: hands and pose]
        direction TB
        S1[MediaPipe Pose + Hands<br/>sample at 15 fps] --> S2[Feature construction<br/>144 raw -> 810 per frame]
        S2 --> S3[Sign segmentation<br/>split at the rests]
        S3 --> S4[Sign classifier<br/>TCN -> BiGRU -> attention]
        S4 --> S5[Language model<br/>Qwen2.5-1.5B or Claude]
        S5 --> SENT[/English sentence/]
    end

    subgraph FACE[Branch 2 - Face branch: emotion]
        direction TB
        F1[Sample ~5 frames/s] --> F2[Haar cascade<br/>largest face]
        F2 --> F3[Crop, 48x48 gray -> 112x112]
        F3 --> F4[ResNet18 + flip TTA<br/>7 emotions]
        F4 --> TL[/Emotion timeline/]
    end

    S3 -. sign start/end times .-> FUS
    SENT --> FUS{{Late fusion by time<br/>fusion.py}}
    TL --> FUS
    FUS --> OUT([Final output:<br/>sentence + per-sign emotion + tone])
```

**Design principle:** each branch is trained and evaluated on its own data; the only thing they share is the
*time axis*. This is why the face model could be trained separately on FER images and the sign model on INCLUDE videos.

---

## 3. Datasets

Two datasets are used — one per branch. A third (ISL-CSLTR) was tried first and abandoned (see §4.0).

### 3.1 INCLUDE / INCLUDE-50 (sign branch)

| Item | Value |
|---|---|
| Source | AI4Bharat, Zenodo record 4010759 (Sridhar et al., ACM Multimedia 2020) |
| License | CC BY-NC-SA 4.0 — **non-commercial use only** |
| Full dataset | 263 ISL words, ≈ 4,300 videos, 44 Zenodo zips (≈ 57 GB) |
| **Subset used** | **INCLUDE-50**: the official 50-word subset, **943 videos** (942 successfully logged) |
| Official split | **675 train / 77 val / 191 test** (2 of the 50 words have no test clip) |
| Content of each video | One signer, one word, standing in front of a board, upper body visible; original 1920×1080, 25 fps, `.MOV`; the hands start and end in a rest position |
| Clips per word | 14–21 |
| Categories (15) | Adjectives, People, Places, Pronouns, Greetings, Animals, Colours, Clothes, Days & Time, Home, Means of Transportation, Seasons, Electronics, Jobs, Society |
| Signers | ≈ 7 in INCLUDE overall (per the iSign paper); **which signer is in which split is unknown** |

![Dataset composition](images/dataset_composition.png)

**The 50 words**

| Category | Words |
|---|---|
| Adjectives (11) | loud, quiet, happy, long, short, big large, small little, hot, new, good, dry |
| People (4) | Father, Brother, Boy, Girl |
| Places (4) | House, Court, Store or Shop, Bank |
| Pronouns (3) | I, it, you (plural) |
| Greetings (3) | Hello, Good Morning, Thank you |
| Animals (3) | Dog, Bird, Cow |
| Colours (3) | Red, Black, White |
| Clothes (3) | Hat, T-Shirt, Shoes |
| Days & Time (3) | Monday, Year, Time |
| Home (3) | Window, Pen, Paint |
| Jobs (2) | Teacher, Priest |
| Transport (2) | Car, train ticket |
| Society (2) | Election, Death |
| Seasons (2) | Summer, Fall |
| Electronics (2) | Fan, Cell phone |

**Data handling done in this project (`data/include_dataset.py`)**

1. **Metadata** (official split) is read from the Hugging Face parquet copy `ai4bharat/INCLUDE`.
2. **Selective download.** The videos of a subset are scattered over all 44 zips. Instead of downloading 57 GB, the script reads each
   zip's central directory and fetches only the needed files with **HTTP range requests** (≈ 12.5 GB), checking every file's **CRC**.
3. **Metadata repair.** Duplicate rows are dropped, and each video is labelled by its **folder name** because 14 metadata rows carry a wrong label.
4. **Landmark extraction** (MediaPipe) is done once per video and cached as `(frames, 144)` arrays, so training never decodes video.
   Extraction log (`results/extraction_log.json`): hands found in on average **89.9 %** of frames; 15.6 % of frames have a hand found *only* by the crop-retry; 11 videos have a hand in fewer than half of their frames.

### 3.2 FER2013 and FER+ (face branch)

| | FER2013 | FER+ |
|---|---|---|
| Source | Kaggle `deadskull7/fer2013` (`fer2013.csv`) | Microsoft `FERPlus` (`fer2013new.csv`) |
| Images | 35,887 grayscale **48×48** faces | The same images, **relabelled** |
| Labels | One original label (noisy) | **10 crowd-workers vote per image**; label = majority vote |
| Classes (order 0–6) | Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral | same 7 |
| Rows removed | none | rows whose winner is *contempt / unknown / not-a-face* → 35,887 → **35,272** |
| Split (train / PublicTest / PrivateTest) | 28,709 / 3,589 / 3,589 | 28,224 / 3,529 / 3,519 |
| Role | image source + original labels | cleaner labels (the final model uses these) |

Usage of splits: **Training** to fit, **PublicTest** to choose the best epoch, **PrivateTest** evaluated once at the end.
Class imbalance is severe: *Disgust* has only **236** of 28,224 FER+ training images.

**What each image is:** a 48×48 8-bit grayscale crop of one face (mostly frontal, collected from web image search, in the wild: varied age, pose, lighting, occlusion), stored as a row of 2,304 pixel values in the CSV. FER2013 has one label per image. FER+ keeps the same images but stores, per image, the **vote counts of 10 annotators** over 8 emotions plus *unknown* and *not-a-face* (columns: `neutral, happiness, surprise, sadness, anger, disgust, fear, contempt, unknown, NF`).

**FER+ images per class and split** (majority vote, counted from `emotion_fer/data/fer2013new.csv`; total 35,272 kept of 35,887):

| Class | Training | PublicTest | PrivateTest | Total | Share of training set |
|---|---|---|---|---|---|
| Angry | 2,711 | 339 | 359 | 3,409 | 9.6 % |
| Disgust | 236 | 40 | 28 | 304 | 0.8 % |
| Fear | 807 | 93 | 116 | 1,016 | 2.9 % |
| Happy | 7,612 | 902 | 933 | 9,447 | 27.0 % |
| Sad | 3,928 | 443 | 480 | 4,851 | 13.9 % |
| Surprise | 3,462 | 458 | 430 | 4,350 | 12.3 % |
| Neutral | 9,468 | 1,254 | 1,173 | 11,895 | 33.5 % |
| **Total** | **28,224** | **3,529** | **3,519** | **35,272** | |

**FER2013 (original labels) PrivateTest images per class** (from the saved evaluation): Angry 491, Disgust 55, Fear 528, Happy 879, Sad 594, Surprise 416, Neutral 626 (= 3,589). The training-split class shares are in the figure below (only the CSV `fer2013.csv`, which is not stored in the repo, would give exact counts).

![Class distribution of the training split, FER2013 vs FER+](images/fig1_class_distribution.png)

Note how the relabelling changes the data: FER+'s majority vote assigns far fewer images to Fear and Angry and far more to *Neutral* (Fear 14.3 % → 2.9 %, Angry 13.9 % → 9.6 %, Neutral 17.3 % → 33.5 %; part of the shift is rows removed as contempt / unknown / not-a-face), which makes FER+ cleaner but more imbalanced. That is why class weighting matters (§4.6).

![Class weights](images/fig2_class_weights.png)

### 3.3 Other data files in the repo

| File | Content |
|---|---|
| `outputs/include50/labels.json` | the 50 class names (index = class id) |
| `data/english_references.json` | 39 gloss sequences (2–3 signs) × 2 English reference sentences (author-written) — used for BLEU/ROUGE |
| `outputs/include50/demo_videos/*.mp4` | 5 demo sentences built by joining INCLUDE test clips (`make_demo_videos.py`) |
| `outputs/include50/app_log.jsonl` | one JSON line per translation made in the web app |
| `results/*.json` | `evaluation_test`, `classifier_report`, `ablation_results`, `english_eval`, `extraction_log` |

---

## 4. Stage-by-stage

Each stage lists: **What was done → How it works internally → Why this choice over the alternatives**.

### 4.0 The first attempt that was abandoned (ISL-CSLTR)

The project first tried an **end-to-end continuous model** (TCN-BiGRU + CTC → gloss → English) on **ISL-CSLTR**
(100 sentences, ≈ 5 videos each). Best result: **25 % exact sentence match** on unseen recordings — it overfitted because there are far too
few videos per sentence. **Decision:** recognise **one sign at a time** on a dataset with many videos per word (INCLUDE), cut continuous video
into signs with a rule, and let a language model build the sentence. That code was removed; results remain on Google Drive.

```mermaid
flowchart LR
    A[ISL-CSLTR<br/>100 sentences x ~5 videos] --> B[End-to-end CTC model<br/>25% exact match - overfits]
    B -->|too little data per sentence| C[Switch to INCLUDE<br/>14-21 videos per word]
    C --> D[Isolated sign classifier<br/>98.4% top-1]
    D --> E[+ rest-based splitter + language model]
```

### 4.1 Stage 1 — Landmark extraction (video → numbers)

**What was done.** Each video is sampled at **15 fps** by timestamp. For each frame, MediaPipe Tasks gives
**6 upper-body pose points** (shoulders, elbows, wrists) and **21 points per hand** → `6×3 + 2×21×3 = 144` numbers/frame.

![Landmark overlay (pose in blue, left hand red, right hand green)](images/landmarks_overlay.jpg)

**How it works internally.**

```mermaid
flowchart TD
    A[Frame] --> B[PoseLandmarker<br/>6 pose points]
    A --> C[HandLandmarker<br/>whole frame]
    C -->|hand found| E
    C -->|hand missed| D[Hand-crop retry:<br/>full-resolution crop around the pose wrist<br/>re-run HandLandmarker]
    D --> E[Assign left/right by matching<br/>hand wrist to pose wrists]
    B --> E
    E --> F[(frames x 144 array)]
```

* **Hand-crop retry** — hands are tiny in 1920×1080 frames and the whole-frame detector misses them; retrying on a crop around the pose wrist
  recovers the hand in 15.6 % of frames (without it, ≈ 74 % of frames have a hand; with it, 89.9 %).
* **Left/right assignment** matches each detected hand's wrist to the pose wrists, so it does not depend on MediaPipe's handedness label.
* Optional face landmarks (`use_face`) exist but are **off**: on ISL-CSLTR they *lowered* exact match from 25 % to 19 %.
* Models are downloaded automatically to `mediapipe_models/` (`pose_landmarker_full.task`, `hand_landmarker.task`, `face_landmarker.task`).

**Why MediaPipe (and landmarks) rather than raw pixels / other pose tools?**

| Alternative | Why not |
|---|---|
| Raw video + 3D CNN / video transformer (I3D, VideoMAE) | needs large data and a GPU; with 14 training clips/word it overfits and learns the background/signer. Landmarks remove appearance entirely. |
| OpenPose / HRNet / MMPose | heavier setup, GPU-oriented; MediaPipe runs on a laptop CPU and has a hand model that is accurate on fingers. |
| MediaPipe *Holistic* (legacy) | deprecated API; the newer **Tasks** API lets us run pose and hands separately and add the **hand-crop retry**. |
| Landmark features (chosen) | tiny (144 numbers/frame), signer- and background-independent, fast, privacy-friendlier (no pixels stored). |

### 4.2 Stage 2 — Feature construction / normalisation

**What was done / how it works** (`data/preprocessing.py`):

| Step | Operation | Why |
|---|---|---|
| 1 | Centre every point on the **mid-shoulder** | removes where the signer stands |
| 2 | Divide by the video's **median shoulder width** (one value per video) | removes distance from camera / body size. *Median per video, not per frame*, because per-frame scale explodes when shoulders are mis-detected |
| 3 | **Hand shape**: each hand re-expressed relative to its own wrist, scaled by hand size (+126) | the network sees *finger configuration*, independent of where the hand is |
| 4 | **Velocity** and **acceleration** (1st/2nd differences) | motion is half of a sign |
| 5 | Missing hands stay zero (and short gaps are interpolated) | |

Result: **144 → 270 → ×3 (value, velocity, acceleration) = 810 features per frame.**

**Augmentation (training only, on the fly):** left-right mirroring (as if left-handed), speed change 0.8–1.2×, rotation/scale,
Gaussian noise (σ 0.01), landmark dropout (10 %), time masking (one span ≤ 10 % of the clip). Chosen because the dataset is small and
signers differ in speed, handedness and camera angle.

### 4.3 Stage 3 — Sign classifier (the recogniser)

**What was done.** A 1.01 M-parameter (4.0 MB) network classifies a clip of one sign into one of 50 words.

```mermaid
flowchart LR
    X[810 x T features] --> N[LayerNorm + Linear 810->128]
    N --> T[TCN: 4 residual blocks<br/>kernel 3, dilation 1-2-4-8<br/>receptive field 61 frames]
    T --> G[BiGRU 2 layers<br/>hidden 128 per direction]
    G --> A[Attention pooling<br/>weights each frame]
    A --> D[Dropout 0.4] --> L[Linear 256->50] --> P[(softmax: 50 word probabilities)]
```

* **TCN** (dilated, non-causal convolutions) captures local motion patterns at several time scales in parallel.
* **BiGRU** adds order/context over the whole sign in both directions.
* **Attention pooling** lets the model focus on the frames where the sign is made instead of resting frames (masked for padding).
* **Training**: AdamW (lr 1e-3, wd 1e-3), 5-epoch warm-up + cosine decay, batch 16, label smoothing 0.1, dropout 0.4, gradient clip 5,
  mixed precision, early stopping (patience 25, max 100 epochs) on validation top-1. Best-validation checkpoint is evaluated **once** on test.
  Trained on a Colab GPU; fits easily in 8 GB.

**Why this architecture? — the ablation (6 variants × 3 seeds, `run_ablation.py`)**

![Ablation](images/ablation.png)

| Variant | Test top-1 (mean ± std) | Params |
|---|---|---|
| full: TCN → BiGRU → attention (**proposed**) | 95.6 ± 1.1 | 1.009 M |
| no attention (mean pooling) | 95.5 ± 1.3 | 1.009 M |
| no TCN | 95.8 ± 2.0 | 0.613 M |
| no BiGRU | **97.0 ± 0.9** | 0.508 M |
| plain GRU baseline | 96.0 ± 1.1 | 0.613 M |
| MLP on mean of frames (no temporal model) | 85.5 ± 1.6 | 0.112 M |

*Honest reading:* the temporal models are all within ≈ 1.5 points of each other (differences are about the seed noise); the only large effect is
that **temporal modelling matters** (85.5 → ≥ 95.5). The full model was kept as the proposed design; the no-BiGRU variant is slightly higher and smaller, which
is reported rather than hidden. Single-seed headline: **98.4 % top-1, 100 % top-5, macro-F1 98.2 %**, 95 % bootstrap CI 96.3–100 % (191 test clips), median latency **4.3 ms/clip** on GPU.
Only 3 test errors: Dog→Store or Shop, Summer→Court, happy→T-Shirt.

**Why not other recognisers?**

| Alternative | Why not |
|---|---|
| Transformer / ST-GCN / graph-attention on skeletons | more parameters, more data-hungry; at ≈ 14 clips/word a 1 M-param TCN-GRU already reaches the ceiling set by data. |
| Pretrained video models | tied to pixels and large GPUs. |
| Plain GRU / MLP | ablation: MLP is ≈ 10 points worse; plain GRU is no better and loses the multi-scale convolution. |

### 4.4 Stage 4 — Splitting a continuous video into signs

**What was done.** INCLUDE only has isolated signs, so the system must itself cut a sentence video into signs. `utils/segmentation.py` uses a
**rule on wrist height and speed** — no training, no annotation.

Heights are in **shoulder widths below the shoulder line** (INCLUDE rest ≈ 1.6, signing 0–0.9):

```mermaid
flowchart TD
    A[Per frame: both wrist heights + wrist speed] --> B{Both wrists y > 1.5?<br/>fully down}
    B -- yes --> R[REST]
    B -- no --> C{Both wrists y > 1.2<br/>AND speed < 0.15 / frame?}
    C -- yes --> R
    C -- no --> S[SIGN frame]
    R --> D[Rests shorter than 2 frames<br/>do not split a sign]
    S --> D
    D --> E[Raised stretches shorter than<br/>4 frames are dropped as noise]
    E --> F[Each sign widened by 3 frames of rest<br/>never into a neighbour]
    F --> G[(list of start,end frames)]
```

![Segmentation of Brother-Car-new: wrist height (top), wrist speed (bottom), detected signs shaded](images/Brother_Car_new_segmentation.png)

*Reading the plot:* the three shaded blocks are the detected signs; between them both wrists sink to ≈ 1.45–1.5 (rest) and speed drops to ≈ 0.

Why height is the main cue and speed only a helper: many signs **hold the hands still** mid-sign, so a *speed-only* pause detector cuts one sign in two. The speed condition
only protects signs that move low (e.g. "Fall") from being mistaken for a rest. The "fully down regardless of speed" rule handles signers who pass through the rest in 1–2 frames.

**Evaluation** (`evaluate_sentences.py`, 300 synthetic sentences of 2–5 test clips joined directly):

| Splitting | Word WER | Word accuracy | Sentence exact | Sign count right |
|---|---|---|---|---|
| Automatic (this rule) | 2.9 % | 97.1 % | 89.7 % | 99.7 % |
| True boundaries (oracle) | 1.2 % | 98.8 % | 95.7 % | 100 % |

(The README's earlier table lists the older 96.2/97.2 % single-rule experiments; the table above is the paper's final run.)
A "still-only everywhere" rule scored well *only* because the test joins had an artificial smooth pause; on three clips joined directly it merged them into one sign, which is why the final combined rule was chosen.

**Why a rule instead of a learned segmenter (transformer boundary models, CTC, etc.)?** Learned segmenters need continuous, boundary-annotated ISL data, which does not exist at this scale
for ISL. A transparent rule needs none, runs instantly and is easy to debug. **Cost:** it requires the signer to pause (see §8).

### 4.5 Stage 5 — Words → English sentence (language model)

**What was done.** ISL has **no articles, no "to be", no tense endings, and a different word order**, so a plain join (`Brother Car new.`) is not English.
`sentence_builder.py` sends the ordered sign words to a language model with a short ISL-grammar instruction and 7 worked examples.

```mermaid
flowchart TD
    A[Recognised signs + confidences] --> B{confidence < 60%?}
    B -- yes --> C["write as 'Hat / Fall (unsure)'<br/>model picks ONE option"]
    B -- no --> D[write the word]
    C --> E[Prompt = system rules + 7 examples + signs]
    D --> E
    E --> F{Backend}
    F -- local default --> G[Qwen2.5-1.5B-Instruct<br/>greedy decoding]
    F -- claude optional --> H[Claude via Anthropic API<br/>low effort]
    G --> I{Every sign used?}
    H --> I
    I -- no, once --> J[Ask again naming the missing signs]
    J --> K[keep the answer missing fewer signs]
    I -- yes --> K
    K --> L[(English sentence)]
    G -. model/network error .-> M[Fallback: plain word join<br/>app always answers]
```

Key rules in the prompt: *every signed word must appear*; *do not add places, times, people or details that were not signed*; reply with one short sentence.

**Why a language model and why these two backends?**

| Option | Verdict |
|---|---|
| Word concatenation | BLEU-4 **3.9** — not English |
| Rule/template grammar | brittle, cannot cover unseen combinations |
| Train a gloss→English model | needs paired ISL-gloss/English data, which is scarce |
| **Qwen2.5-1.5B-Instruct (default)** | free, offline after one ~3 GB download, runs on CPU, no data leaves the machine → BLEU-4 **55.2** |
| **Claude (optional)** | more natural sentences, quick on CPU-only PCs; needs an API key and internet; only sign *words* (never video) are sent; **not evaluated in the paper** |

Evaluation (37 usable gloss sequences × 5 clip draws, author-written references): Qwen BLEU-4 **55.2 ± 1.5**, ROUGE-L 78.9 vs concatenation 3.9 / 57.1;
on true glosses (upper bound) 62.4 / 83.2. Sign coverage 94.1 % — the model omits a sign in ≈ 3–6 % of cases (that is why the retry exists).
Two evaluation items are also few-shot examples (effect ≈ −1.5 BLEU, disclosed).

### 4.6 Stage 6 — Facial-emotion model (face branch)

**What was done.** Three ResNet18 models were trained and compared; the best is used at inference.

| Run | Labels | Class weights |
|---|---|---|
| `fer2013` | original FER2013 | none |
| `ferplus` | FER+ majority vote | **full** inverse frequency (Disgust weight 17.1) |
| `ferplus_soft` | FER+ majority vote | **softened**: sqrt of full, clipped to 0.5–3.0 (Disgust 3.0) |

```mermaid
flowchart LR
    A[48x48 gray face] --> B[resize 112x112<br/>repeat to 3 channels<br/>ImageNet normalise]
    B --> C[ResNet18 ImageNet-pretrained]
    C --> D[Dropout 0.3 + Linear 512->7]
    D --> E[softmax, averaged with<br/>mirrored copy = flip TTA]
```

Training: AdamW (backbone lr 1e-4, head 1e-3, wd 1e-2), cosine 20 epochs, label smoothing 0.1, batch 128, seed 42, mixed precision. Augmentation: random resized crop (0.8–1), flip, rotation ±15°,
brightness/contrast 0.3, random erasing 0.25. Trained on a Colab T4 (`colab/Emotion_FER_Training.ipynb`, ≈ 30–60 min for all three).

![Training curves](images/fig3_training_curves.png)

| PrivateTest (single run each, flip TTA) | FER2013 | FER+ full | **FER+ soft (chosen)** |
|---|---|---|---|
| Accuracy | 69.30 % | 75.13 % | **83.09 %** |
| Macro-F1 | 67.96 % | 65.67 % | **74.83 %** |
| Disgust F1 | 70.8 | 11.5 | 52.8 |
| Disgust predicted / true | 41 / 55 | **284 / 28** | 25 / 28 |

Per-class F1 of the chosen model: Angry 80.9, Disgust 52.8, Fear 59.1, Happy 91.9, Sad 69.1, Surprise 85.6, Neutral 84.4.

![Metric comparison of the three runs](images/fig4_metric_comparison.png)

![Per-class F1 of the three runs](images/fig5_per_class_f1.png)

![Confusion matrices](images/fig6_confusion_matrices.png)

**Per-epoch training numbers** (training loss / validation accuracy on PublicTest, from `emotion_fer/results/*.json`; FER2013 and FER+ validation sets differ, so compare the *shape* of each curve, not the columns):

| Epoch | FER2013 loss / val | FER+ full loss / val | FER+ soft loss / val |
|---|---|---|---|
| 1 | 1.564 / 55.6% | 2.170 / 33.9% | 1.618 / 66.9% |
| 2 | 1.343 / 59.5% | 1.884 / 35.2% | 1.343 / 73.6% |
| 3 | 1.266 / 61.1% | 1.763 / 55.3% | 1.242 / 76.2% |
| 4 | 1.212 / 63.6% | 1.700 / 64.6% | 1.187 / 79.0% |
| 5 | 1.173 / 63.2% | 1.644 / 60.8% | 1.141 / 78.7% |
| 6 | 1.137 / 64.7% | 1.602 / 68.1% | 1.109 / 80.2% |
| 7 | 1.105 / 65.1% | 1.560 / 65.7% | 1.077 / 79.9% |
| 8 | 1.070 / 66.4% | 1.529 / 67.6% | 1.049 / 81.7% |
| 9 | 1.039 / 65.0% | 1.502 / 66.6% | 1.023 / 80.4% |
| 10 | 1.009 / 66.1% | 1.483 / 64.2% | 1.004 / 82.0% |
| 11 | 0.979 / 67.2% | 1.447 / 74.7% | 0.976 / 82.2% |
| 12 | 0.947 / 67.3% | 1.418 / 73.9% | 0.953 / 81.1% |
| 13 | 0.919 / 66.4% | 1.413 / 75.2% | 0.941 / 81.7% |
| 14 | 0.896 / 67.4% | 1.399 / 74.9% | 0.926 / 82.2% |
| 15 | 0.872 / 67.5% | 1.380 / 72.5% | 0.910 / 82.3% |
| 16 | 0.853 / 67.9% | 1.356 / 75.2% | 0.894 / 82.9% |
| 17 | 0.847 / 68.2% | 1.357 / 74.1% | 0.892 / 82.6% |
| 18 | 0.828 / 68.3% | 1.347 / 74.5% | 0.884 / 82.4% |
| 19 | 0.824 / 68.4% | 1.343 / 75.0% | 0.879 / 82.7% |
| 20 | 0.819 / 68.3% | 1.348 / 74.6% | 0.879 / 83.0% |

The full-weight run starts at 33.9 % (epoch 1) and oscillates (e.g. 74.7 → 73.9 → 75.2 → 74.9 → 72.5), the effect of the 17× Disgust weight; the soft-weight run is already at 66.9 % in epoch 1 and climbs steadily. Best epochs: FER2013 19, FER+ full 13, FER+ soft 20 (epoch 20 is the last, so the soft model may still have been improving slightly).

**Sample photo predictions** (`emotion_fer/predict.py`, best model `ferplus_soft`; frames from the demo videos, the face box colour = predicted emotion):

![Emotion predictions on four demo frames](images/emotion_photo_predictions.jpg)

| Frame | Sentence produced by `sentence.py` |
|---|---|
| 1. Brother_Car_new @ 1.7 s | "The person might be happy with a cheerful, smiling expression (52% confidence), though neutral is also possible (21%)." |
| 2. I_happy @ 3.4 s | "The person might be happy with a cheerful, smiling expression (41% confidence), though neutral is also possible (22%)." |
| 3. Brother_Car_new @ 3.6 s | "The person might be surprised with raised brows and an open look of astonishment (51% confidence), though neutral is also possible (36%)." |
| 4. I_happy @ 0.6 s | "The person seems to be neutral with a calm, relaxed expression (75% confidence)." |

Frame 3 is a good example of the limitation in §8: the signer's **hand is right next to the face while signing**, and the model reads the frame as "surprise". This is most likely a sign-language artefact, not an emotion (I did not verify the cause). The wording hedges ("might be…") when confidence is low.

**Why these choices?**

* **ResNet18 pretrained** — small enough for CPU inference, pretrained features help on small 48×48 images. Larger nets add latency for little gain here.
* **FER+ over FER2013** — FER2013 labels are noisy; FER+ re-labels by 10-person vote, giving a cleaner target. (Scores of the two are **not directly comparable**: different labels and test sets.)
* **Soft class weights** — full weights over-predicted Disgust (284 predictions for 28 true samples) and *lowered* macro-F1 even though accuracy rose; softening fixed that. The best model is therefore chosen by **macro-F1, not accuracy** (`compare.py`).

### 4.7 Stage 7 — Emotion over a video

`emotion_recognizer.py` (a self-contained copy of the inference code, because `emotion_fer/` has file names that clash with the main project's `config.py` and `models/` — only its checkpoint is loaded):

1. Sample ≈ 5 frames per second.
2. **Haar cascade** (OpenCV) finds faces; the **largest face** is taken as the signer.
3. Crop (5 % margin) → 48×48 gray → 112×112 → ResNet18 + flip TTA → 7 probabilities.
4. Frames with no face give `None` (shown hatched grey in the timeline plot).

**Why Haar cascade?** Zero extra download, very fast on CPU, adequate for a frontal signer facing the camera. **Weakness:** can miss turned or small faces (a modern detector such as MediaPipe Face / RetinaFace would be the upgrade).

### 4.8 Stage 8 — Fusion

`fusion.py` — **late fusion by timing**:

```mermaid
flowchart TD
    A[Signs with start/end frames] --> C[Per sign: mean emotion probabilities<br/>over frames start..end]
    B[Emotion timeline, ~5 samples/s] --> C
    B --> D[Overall: mean over first sign start .. last sign end]
    A --> D
    D --> E{Top emotion confidence}
    E -- "< 40%" --> F["sentence stays plain<br/>'(emotion unclear)'"]
    E -- ">= 40%" --> G[Tone table:<br/>Happy → '!' + 'said happily'<br/>Sad → 'said sadly'<br/>Angry → '!' 'said angrily'<br/>Surprise → '!' 'with surprise'<br/>Fear → 'said fearfully'<br/>Disgust → 'with disgust'<br/>Neutral → 'said calmly']
    B -- no face at all --> H["'(signer's face not visible...)'"]
```

**Why late fusion?** The two branches use different data, models and sampling rates; fusing at the end keeps them independently trainable and testable, and one can fail gracefully without the other
(no face → still a sentence). Early/feature-level fusion would need paired sign+emotion training data that does not exist for ISL.
**Caveat:** fusion is a **demonstration**, not an evaluated component (see §8).

### 4.9 Stage 9 — Web app

`app.py` (Gradio): upload or record → **Translate**. Tabs: *Translate*, *How to sign*, *How it works*, *Model accuracy*. Checkbox *"Also read the signer's facial emotion"*; backend radio `local`/`claude`; one-click demo videos.
Internals: the video is re-encoded to 30 fps MP4 with ffmpeg (browser `.webm` recordings often report a wrong frame rate/frame count) → `MultimodalTranslator.translate()` → HTML result card (sentence, final line, sign table with time/confidence/other guesses/face emotion, "unsure" notes) →
one line appended to `outputs/include50/app_log.jsonl`. Without the emotion model, the app still translates and shows a note. `run_app.bat` installs packages on first run and opens http://localhost:7860.

**Why Gradio?** Video upload + webcam recording + examples in a few lines, runs on a laptop or Colab (`--share` public link).

### 4.10 Stage 10 — Evaluation and the paper

| Script | Purpose |
|---|---|
| `train.py` | train/evaluate classifier → `evaluation_test.json` |
| `classifier_report.py` | per-word metrics, bootstrap CI, confusion matrix, latency |
| `run_ablation.py` | 6 variants × 3 seeds |
| `evaluate_sentences.py` | splitting + recognition on 300 synthetic sentences |
| `evaluate_english.py` | BLEU / ROUGE-L / coverage of generated English |
| `evaluate_real_videos.py` | real continuous signing (**never run yet** — needs recordings + manifest) |
| `test.py` | 25 unit tests (24 pass; the 25th is a Windows console encoding error, not a logic failure) |
| `paper/ieee_paper.tex` | IEEEtran paper with the workflow figure and 15 recent references |
| `AUDIT.md` | verified list of risks and paper-readiness checklist |

---

## 5. Internal and external working

### 5.1 External view (what the user sees)

```mermaid
sequenceDiagram
    actor U as User / signer
    participant W as Web app (Gradio)
    participant P as Pipeline
    U->>W: upload video or record with webcam
    U->>W: tick "read emotion" (optional), press Translate
    W->>W: ffmpeg -> 30 fps MP4
    W->>P: MultimodalTranslator.translate(video)
    P-->>W: signs, sentence, emotion, final line
    W-->>U: result card (sentence, final line, sign table)
    W->>W: append to app_log.jsonl
```

### 5.2 Internal view (data shapes through the pipeline)

```mermaid
flowchart LR
    V["video<br/>1920x1080 @25fps"] -->|"sample 15 fps"| L["landmarks<br/>(T, 144)"]
    L -->|"normalise"| N["(T, 144) shoulder-centred"]
    N -->|"find_sign_segments"| SEG["[(s1,e1),(s2,e2),...]"]
    N -->|"+hand shape, +vel, +acc"| FEAT["per sign (t, 810)"]
    SEG --> FEAT
    FEAT -->|"SignClassifier"| PR["50 probabilities<br/>word + confidence + top-5"]
    PR -->|"SentenceBuilder"| SE["'My brother has a new car.'"]
    V -->|"5 fps, Haar, ResNet18"| TL["timeline [(t, 7 probs | None)]"]
    SEG --> FU["fusion"]
    TL --> FU
    SE --> FU
    FU --> FIN["final text + per-sign emotion"]
```

Two points that are easy to miss:
* Segmentation works on **normalised base features** (144-d) before derivatives are added, because the thresholds are in shoulder widths.
* Training never touches video: features are pre-extracted once (`outputs/features*/`), augmentation and derivatives are applied per epoch in `SignDataset`.

### 5.3 Training-time vs inference-time

```mermaid
flowchart TB
    subgraph TRAIN[Training - done once on Colab]
        T1[INCLUDE-50 zips] -->|range-request download| T2[videos]
        T2 --> T3[MediaPipe -> cached features]
        T3 --> T4[SignDataset + augmentation] --> T5[train.py] --> T6[(best_classifier.pt)]
        E1[FER2013 + FER+] --> E2[emotion_fer/train.py x3] --> E3[(ferplus_soft.pt)]
    end
    subgraph INFER[Inference - laptop CPU]
        I1[video] --> I2[recognizer.py + emotion_recognizer.py] --> I3[fusion.py / app.py]
    end
    T6 --> I2
    E3 --> I2
```

External dependencies at inference: PyTorch, MediaPipe, OpenCV, Transformers (Qwen, downloaded once), Gradio, ffmpeg (`imageio-ffmpeg` on Windows); **Anthropic API only if `--backend claude`**.

---

## 6. Sample input and output

All results below were produced by running the code in this repository on the demo videos (`outputs/include50/demo_videos/`, built by joining INCLUDE test clips). The sentence in each is the
language-model step's output as logged in `app_log.jsonl` / the paper evaluation.

### Example A — `Brother_Car_new.mp4` (3 signs, 3 different signers)

**Input** — one frame from the middle of each sign (green box = face found; label = recognised word):

![Input frames](images/Brother_Car_new_frames.jpg)

**Internal: hand/pose landmarks** (blue = pose, red/green = hands):

![Landmarks](images/landmarks_overlay.jpg)

**Internal: where the signs were cut** — see the segmentation plot in §4.4.

**Output — console (`python fusion.py --video ...`):**

```
 0.0- 2.6s  Brother  87%   face: Neutral 62%
 3.0- 6.1s  Car      94%   face: Neutral 63%
 6.7- 8.8s  new      96%   face: Neutral 66%
Signs:     Brother | Car | new
Sentence:  My brother has a new car.
Final:     "My brother has a new car." - said calmly.
```

(sign times are in seconds, `start/15` → frames 0–39, 45–91, 101–132 at 15 fps.)

**Output — fusion timeline** (signs on top, emotion probabilities underneath, on one time axis):

![Fusion timeline](images/Brother_Car_new_fusion.png)

The short yellow bumps (Happy) are momentary expressions inside a sign; the per-sign *average* stays Neutral, which is what the rule uses.

### Example B — `I_happy.mp4`

![Frames](images/I_happy_frames.jpg)
![Segmentation](images/I_happy_segmentation.png)

```
 0.0- 1.4s  I      93%   face: Neutral 74%
 2.1- 3.9s  happy  97%   face: Neutral 48%
Sentence:  I am happy.
Emotion:   Neutral (62%)   [face found in 22/22 sampled frames]
Final:     "I am happy." - said calmly.
```

![Fusion timeline](images/I_happy_fusion.png)

The signer's face genuinely is mostly neutral in this clip, so "said calmly" is the correct reading of the face, not a fusion error. The saved raw results are in `docs/images/*_result.json`.

### Example C — what a different emotion would give

`fuse_text()` is deterministic, so for the same sentence and a confident (≥ 40 %) overall emotion:

| Overall emotion | Output |
|---|---|
| Happy | `"My brother has a new car!" - said happily.` |
| Sad | `"My brother has a new car." - said sadly.` |
| Neutral | `"My brother has a new car." - said calmly.` |
| top confidence < 40 % | `"My brother has a new car." (emotion unclear)` |
| no face detected | `"My brother has a new car." (signer's face not visible, so no emotion could be read)` |

> This table is the documented behaviour of `fuse_text()` in `fusion.py`; the repository has no real demo clip with a clearly happy/sad signer (see §8).

### Example D — the app log (real entry)

```json
{"video": "Brother_Car_new.mp4", "backend": "local", "sentence": "My brother has a new car.",
 "signs": [{"word": "Brother", "confidence": 0.928, "top": [["Brother",0.9275],["Teacher",0.0053],["Monday",0.0049]], "seconds": [0.0, 2.6]},
           {"word": "Car", ...}, {"word": "new", ...}]}
```

The confidence differs slightly from §6A (0.928 vs 0.866 for *Brother*). The app log was written by the web app on 17 Nov; §6A was run directly on the demo file with the current code. I did not investigate the exact cause (the app re-encodes the video with ffmpeg first, which is one likely factor).

---

## 7. Results summary

| Component | Metric | Value | Source |
|---|---|---|---|
| Sign classifier (single seed) | top-1 / top-5 / macro-F1 | **98.4 % / 100 % / 98.2 %** | `results/classifier_report.json` |
| Sign classifier (3 seeds) | top-1 | **95.6 ± 1.1 %** (population std) | `results/ablation_results.json` |
| Model size / speed | params / latency | 1.01 M (4.0 MB) / 4.3 ms per clip (GPU) | classifier_report |
| Splitter + recogniser, 300 synthetic sentences | WER / exact | 2.9 % / 89.7 % (oracle 1.2 % / 95.7 %) | paper Table, `evaluate_sentences.py` |
| English generation | BLEU-4 / ROUGE-L | 55.2 / 78.9 (concat 3.9 / 57.1) | `results/english_eval.json` |
| Emotion (FER+ soft) | accuracy / macro-F1 | 83.09 % / 74.83 % | `emotion_fer/results/` |
| Latency on a CPU laptop | signs + emotion | ≈ 85 s for a short clip; the local LLM step adds minutes (use `--sentence claude` or a smaller `--llm`) | README |
| Fusion | — | demonstration only | — |

For context, the INCLUDE authors report 94.5 % top-1 on INCLUDE-50; **not a like-for-like comparison** (their split lists 766/192 videos; ours de-duplicates to 675/77/191).

---

## 8. Limitations and honest caveats

(from `AUDIT.md`, verified against the repo)

1. **No real continuous-signing evaluation.** All sentence results use *joined isolated test clips*. `evaluate_real_videos.py` has never been run. Claim "synthetic continuous sentences" only.
2. **Signs must be separated by a pause.** Fast signing and co-articulation are untested; the splitter depends on the hands returning to rest.
3. **Fixed 50-word vocabulary.** Words outside INCLUDE-50 are mapped to the nearest known word (confidence may be low → "unsure" handling).
4. **Fusion is not evaluated.** FER models are trained on posed photos of non-signers; in sign language the face also carries **grammar** (eyebrows for questions, mouth shapes), so some facial movement is not emotion. One demo clip, neutral face.
5. **Signer overlap between train/val/test is unknown** → "signer-independent" cannot be claimed.
6. **Possible tuning leakage:** segmentation thresholds were set from INCLUDE statistics that may include test clips.
7. **English references are author-written, short (2–3 glosses), not checked by an ISL annotator**; BLEU-4 on such short sentences is unstable.
8. **Headline vs mean:** 98.4 % is a single seed; the 3-seed mean (95.6 %) is the number to lead with.
9. **Emotion:** single training run per model; model chosen on PrivateTest (mildly optimistic); Haar detection misses turned faces.
10. **Privacy:** the Claude backend sends sign *words* (never video) to an external API; `app_log.jsonl` stores every translation locally.
11. **License:** INCLUDE is CC BY-NC-SA 4.0 — non-commercial only; do not publish the demo videos.
12. **Reproducibility:** `outputs/` is git-ignored; the numbers in the paper live in `results/` (copied) and on Google Drive. Tag the paper commit.

---

## 9. How to run it

```bat
venv\Scripts\activate
pip install -r requirements.txt

:: full project: sign sentence + emotion, one video
python fusion.py --video outputs\include50\demo_videos\I_happy.mp4
python fusion.py --video my.mp4 --sentence claude        :: needs ANTHROPIC_API_KEY

:: web app
python app.py            :: or double-click run_app.bat  -> http://localhost:7860

:: pieces
python recognizer.py --video my.mp4 --sentence none      :: signs only
python sentence_builder.py --words "Brother | Car | new"
python emotion_recognizer.py my.mp4
python plot_fusion.py --video my.mp4                     :: timeline figure

:: re-train (Colab GPU recommended)
python data/include_dataset.py --subset 50
python train.py --subset 50
python run_ablation.py ; python classifier_report.py ; python evaluate_sentences.py --subset 50 --num 300
cd emotion_fer && python train.py --mode all && python compare.py && python make_plots.py
```

**Files needed to run the app** (git-ignored, copy from Drive `MyDrive/ISL_CSLTR/outputs/include50/`): `checkpoints/best_classifier.pt`, `labels.json`, optional `demo_videos/`. The emotion checkpoints go in `emotion_fer/checkpoints/`.

**Signing tips for good results:** upper body and both hands in view, good light, start with hands down, lower both hands for about half a second between signs, use only the 50 listed words.

Environment variables: `ISL_OUTPUT_DIR`, `ISL_INCLUDE_VIDEOS_DIR`, `ISL_MEDIAPIPE_MODELS_DIR`, `ISL_HAND_CROP` (`0` disables the hand-crop retry).

---

## 10. Repository map

```
├── config.py                  all settings and paths (dataclasses; feature size 810 computed in Config.__post_init__)
├── data/
│   ├── include_dataset.py     INCLUDE splits, range-request download, CRC check, extraction driver
│   ├── feature_extraction.py  MediaPipe Tasks extractor (+ hand-crop retry, left/right assignment)
│   ├── preprocessing.py       normalisation, hand shape, velocity/acceleration, augmentation
│   ├── sign_dataset.py        PyTorch dataset + padding collate
│   └── english_references.json  39 gloss sequences x 2 references
├── models/
│   ├── tcn.py                 dilated residual TCN encoder
│   ├── sign_classifier.py     TCN -> BiGRU -> attention -> 50 classes
│   └── baselines.py           ablation variants
├── utils/segmentation.py      rest-based splitting into signs
├── utils/training_utils.py    checkpointing, logging, schedulers
├── train.py                   train + evaluate classifier
├── recognizer.py              video -> signs (+ sentence)
├── sentence_builder.py        signs -> English (Qwen local / Claude)
├── emotion_recognizer.py      face emotion timeline over a video
├── fusion.py                  late fusion, tone, CLI
├── plot_fusion.py             timeline figure
├── app.py / run_app.bat       Gradio web app
├── make_demo_videos.py        demo sentences from test clips
├── run_ablation.py, classifier_report.py, evaluate_*.py   paper experiments
├── emotion_fer/               self-contained FER2013/FER+ project (train, compare, predict, plots)
├── colab/                     Colab notebooks (sign branch, emotion training)
├── results/                   archived result JSONs
├── figures/, paper/           paper figures and IEEE LaTeX source
├── docs/                      this documentation + images/
└── AUDIT.md, README.md, test.py
```

---

## 11. Glossary

| Term | Meaning |
|---|---|
| ISL | Indian Sign Language |
| Gloss | the written label of a sign (e.g. `Brother`), not a grammatical sentence |
| INCLUDE | AI4Bharat's isolated ISL word dataset |
| Landmark | an (x, y, z) key point of the body/hand found by MediaPipe |
| TCN | Temporal Convolutional Network (dilated 1-D convolutions over time) |
| BiGRU | bidirectional gated recurrent unit |
| Attention pooling | learned weighted average over time steps |
| TTA | test-time augmentation (here: average of the image and its mirror) |
| FER / FER+ | facial-expression recognition dataset / its crowd-relabelled version |
| Macro-F1 | F1 averaged over classes equally — exposes poor rare classes |
| WER | word error rate (1 − word accuracy) |
| BLEU / ROUGE-L | n-gram overlap scores of generated text against references |
| Late fusion | combining the outputs of independent models at the end |
| Rest | the period when the signer lowers both hands between signs |
