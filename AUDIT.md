# Project audit (ISL Sign-to-Sentence + signer emotion)

Audit date: 2026-11-21. Scope: code, docs, results and the existing draft `paper/paper.tex`, checked for
IEEE-paper readiness. **No code or feature was changed.** Everything below was verified against the files, or is marked *not verifiable locally*.

## 1. What was verified

| Check | Result |
|---|---|
| Model size | `SignClassifier` has **1,009,415** parameters (paper: 1.01M). OK |
| Input feature size | **810** per frame (144 base + 126 hand shape = 270, x3 for velocity and acceleration). Matches README. **Paper says 432: wrong** (see 3.1) |
| TCN receptive field | 61 frames (about 4 s at 15 fps) |
| Unit tests (`python test.py`) | 25 run, 24 pass, 1 "error" = Windows console `UnicodeEncodeError` printing a check mark (cp1252). Not a logic failure. Workaround: `set PYTHONIOENCODING=utf-8`. Takes about 210 s on CPU |
| Emotion results | `emotion_fer/results/*.json` match README and paper (FER+ soft: acc 83.09%, macro-F1 74.83%) |
| English references | `data/english_references.json`: 39 items, 2 references each, all **2-3 glosses long** |
| Secrets | No API keys or Kaggle credentials found in tracked or untracked source |
| Imports of deleted modules | None. The removed ISL-CSLTR code is no longer referenced |

## 2. Findings that affect the paper (fix or disclose before submission)

| # | Severity | Finding | What to do |
|---|---|---|---|
| A1 | **High** | **No real continuous-signing evaluation.** All sentence results use joined isolated test clips. `evaluate_real_videos.py` exists but has never been run (the paper has a TODO). | Record 20-50 real sentences with 2+ signers, run it, and report WER/exact match. Without this, claim only "synthetic continuous sentences". |
| A2 | **High** | **Numbers are not reproducible from this repo.** `outputs/` is git-ignored and locally holds no `splits/`, `features*/`, `evaluation_test.json`, `ablation_results.json`, `english_eval.json` or `report/`. The paper's 95.6 ± 1.1, 98.4, 2.9% WER and BLEU 55.2 exist only on Google Drive. The staged deletion of `outputs/splits/*.json` removes the split lists from history. | Copy the result JSON/TeX/CSV files and the split files (small) into a tracked `results/` folder; tag the commit used for the paper. |
| A3 | **High** | **Fusion is not evaluated.** One demo clip, neutral face. FER models are trained on static posed photos, and sign language uses the face for grammar (eyebrows, mouth), so the emotion signal is confounded. | Present fusion as a *demonstration / future-work* component (the paper draft now does), or collect clips with labelled emotion and report accuracy. |
| A4 | **Med-High** | **Signer overlap between train/val/test is unknown.** The paper correctly avoids claiming signer independence. | State it as a limitation (done), or check with the INCLUDE authors / metadata. |
| A5 | **Med-High** | **Possible leakage in segmentation tuning.** Thresholds (1.2 / 1.5 / 0.15) were "set from the observed statistics of INCLUDE clips". If those statistics included test clips, the 300-sentence evaluation is optimistic. | Say which split the thresholds came from; ideally re-derive on train+val only (a one-off script, no feature change). |
| A6 | **Medium** | **Few-shot prompt overlaps the evaluation set.** (`results/english_eval.json`: 37 of 39 items were usable; the overlap items are among the 37.) 2 evaluation items (`I \| happy`, `Father \| Car \| new`) are verbatim few-shot examples in `sentence_builder.py`. | Report BLEU on the other 37 items as well, or footnote it. |
| A7 | **Medium** | **English references are author-written and short** (39 items, 2-3 glosses, 2 references). BLEU-4 on 2-3-word sentences is very unstable. | Have an ISL-fluent annotator check them; add more and longer items; report bootstrap CIs. |
| A8 | **Medium** | **Headline accuracy.** 98.4% is a single seed; the 3-seed mean is 95.6 ± 1.1 (std is `np.std`, population, ddof=0). The no-BiGRU variant scores higher (97.0%). | Lead with the 3-seed mean (the draft does). State the std convention. |
| A9 | **Medium** | **Emotion model selection** uses PrivateTest macro-F1 (`compare.py`) and each model is one run. Test-set selection is mildly optimistic. | Already disclosed in the README; keep the sentence in the paper. |
| A10 | **Low** | Segmentation is cleanly evaluated only when signers pause. Fast signing and co-articulation are untested. | Limitation (included). |
| A11 | **Low** | The Claude backend sends the sign words (not video) to an external API, and `app_log.jsonl` stores every translation locally. | One line in the paper's ethics/privacy note and in the README. |

## 3. Documentation inconsistencies (found, not changed in code)

1. **`paper/paper.tex` says 432 features per frame; the real value is 810.** Corrected in `paper/ieee_paper.tex`.
2. `fusion.py` docstring says "confidence-weighted mean"; the code (`EmotionRecognizer.summarize`) is a **plain mean** of the per-frame probabilities. The paper describes it as a mean.
3. `config.py` defaults `features_per_frame = 432` and `TCNConfig.input_size = 1620` are placeholders overwritten by `Config.__post_init__` (result 810). Harmless but confusing.
4. The `config.py` comment on `use_face` and the README background section refer to ISL-CSLTR, which is no longer in the repo.
5. README "Project Structure" was missing `run_ablation.py`, `classifier_report.py`, `evaluate_english.py`, `evaluate_real_videos.py`, `data/english_references.json` and `paper/`. **Fixed in README.**
6. `.gitignore` entry `.csv` matches only a file literally named `.csv`; use `*.csv` if CSVs should be ignored (it is currently harmless, and the paper tables in `figures/` should stay tracked).
7. `figures/` (root) and `emotion_fer/figures/` hold copies of the same emotion plots; the root copy also has `fig1`.

## 4. Repository hygiene

- A large amount of work is uncommitted (about 30 modified/deleted files plus new modules). Commit before writing up and tag the paper version.
- `outputs/include50/demo_videos-...zip` and demo MOV clips are in a git-ignored folder: fine, but do not publish them (INCLUDE is CC BY-NC-SA 4.0).
- `venv/` is git-ignored: fine.
- Dataset license: non-commercial. State it in the paper and keep the repo licence consistent.

## 5. Paper-readiness checklist

- [x] Problem, method, ablation, synthetic-sentence evaluation, English generation evaluation, emotion model
- [x] Honest limitations section
- [x] IEEEtran version written (`paper/ieee_paper.tex`)
- [ ] Real continuous-signing results (A1), the one experiment reviewers will ask for
- [ ] Results archived and reproducible (A2)
- [ ] Confusion-matrix figure: `classifier_report.py` writes it on Drive; copy it to `paper/figures/` and uncomment the line in the paper
- [ ] Fusion evaluation or demo-only wording (A3)
- [ ] Verify every `\todo` and the three references marked *verify* in the `.tex`
- [ ] Author names, affiliations, funding/ethics statement
- [ ] Compile on Overleaf (IEEEtran is built in) and check the 6-page conference limit
