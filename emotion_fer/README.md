# Facial emotion recognition (FER2013 vs FER+) with sentence output

Three ResNet18 models, one identical pipeline, then a photo tester that prints the emotion **and a generated sentence**.

| Run | Labels | Class weights |
|---|---|---|
| `fer2013` | original FER2013 | none |
| `ferplus` | FER+ (majority vote; contempt / unknown / not-a-face dropped) | full inverse frequency |
| `ferplus_soft` | FER+ | sqrt(inverse frequency), clipped to 0.5-3.0 |

Pipeline: official splits (Training -> train, PublicTest -> pick best epoch, PrivateTest -> scored once),
48x48 gray -> 112x112 RGB, RandomResizedCrop / flip / rotation 15 / brightness+contrast jitter / random erasing,
AdamW (backbone 1e-4, head 1e-3), cosine schedule, label smoothing 0.1, mixed precision (CUDA), 20 epochs, flip TTA.

## Run
```bash
pip install -r requirements.txt
python download_data.py          # FER+ labels + (Kaggle) fer2013.csv  -> data/
python train.py --mode all       # ~minutes/epoch on a GPU; hours on CPU (use Colab/Kaggle GPU)
python compare.py                # table + picks best model -> results/best.json
python predict.py photo.jpg      # annotated image + emotion sentence
python predict.py --webcam       # live
```
`download_data.py` needs a Kaggle login (`~/.kaggle/kaggle.json`) **or** put `fer2013.csv` from
<https://www.kaggle.com/datasets/deadskull7/fer2013> into `data/`.
The Haar face cascade is read from `data/haarcascade_frontalface_default.xml` (falls back to OpenCV's bundled one).

## Results (PrivateTest, flip TTA, one run each)
| | FER2013 | FER+ full weights | FER+ soft weights |
|---|---|---|---|
| Best PublicTest acc | 68.38% | 75.21% | **83.03%** |
| PrivateTest acc | 69.30% | 75.13% | **83.09%** |
| PrivateTest macro-F1 | 67.96% | 65.67% | **74.83%** |
| Disgust predicted / true | 41 / 55 | **284 / 28** | 25 / 28 |

Best model: `ferplus_soft` (saved in `results/best.json`). Figures and LaTeX/CSV tables: `python make_plots.py` -> `figures/`.
Full implementation write-up and the video/sentence fusion are in the project root `README.md`.

## Notes
- FER2013 and FER+ accuracies are **not directly comparable**: FER+ relabels the same images with a crowd majority vote
  and removes ambiguous/non-face rows, so the targets differ. `compare.py` picks the deployable model by PrivateTest macro-F1.
- Full inverse-frequency weights give Disgust (~0.8% of FER+ train) a ~17x weight, which tends to make the model over-predict it;
  the softened variant caps that at 3x.
- Example output: *"The person clearly looks happy with a cheerful, smiling expression (91% confidence)."*
