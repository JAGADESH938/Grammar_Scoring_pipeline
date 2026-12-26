# Spoken Grammar Scoring Engine (MOS Likert 0–5)

A multimodal machine learning pipeline that predicts continuous **MOS Likert Grammar Scores (`0.0` to `5.0`)** from 45–60 second spoken `.wav` audio samples.

Built as a self-contained, reproducible, GPU-ready Jupyter Notebook (`grammar_scoring_pipeline.ipynb`) for **Google Colab** and **Kaggle**.

---

## Problem Statement

Given spoken English audio files (`.wav`), build a regression model that outputs a continuous grammar proficiency score in `[0, 5]` aligned with the MOS Likert Grammar Score rubric.

### Dataset Summary
| Split | Files | CSV | Notes |
| :--- | :---: | :--- | :--- |
| **Train** | `769` | `train.csv` | Columns: `filename,label` (half-step values from `0.0` to `5.0`) |
| **Test** | `216` | `test.csv` | Columns: `filename,label` (placeholder `-1`) |

> **Dataset integrity note:** In the provided `Dataset_Final` folder, `sample_submission.csv` contains `204` rows and only overlaps `25` files with `test/`. This pipeline validates all filenames against `test/` and builds `submission.csv` directly from `test.csv`.

### Grammar Score Rubric
| Score | Description |
| :---: | :--- |
| **0** | *(Observed in 37 train clips)* Silent, empty, or non-scorable audio. |
| **1** | Struggles with proper sentence structure and syntax; limited/memorized patterns. |
| **2** | Simple structures with consistent basic errors or incomplete sentences. |
| **3** | Decent grasp of either sentence structure or grammar, with errors in the other. |
| **4** | Strong control of grammar and syntax; occasional minor, non-disruptive errors. |
| **5** | High grammatical accuracy and adept control of complex language structures. |

---

## Approach & Pipeline Architecture

Grammar proficiency is primarily a **linguistic** property, while acoustic signals help identify **silence (`0.0`), pauses, and fluency**. This solution combines three feature branches with leak-free **5-Fold Stratified Cross-Validation** and weighted ensembling:

```text
Raw Audio (.wav, 16 kHz mono)
  │
  ├──► Branch A: Acoustic Features (librosa)
  │       Duration, voiced duration, silence ratio, RMS energy,
  │       zero-crossing rate, spectral descriptors, MFCC 1–13 + delta MFCCs
  │
  ├──► Branch B: Speech-to-Text (OpenAI Whisper ASR)
  │       Verbatim English transcript + confidence metrics
  │       (avg_logprob, no_speech_prob, compression_ratio, segment count)
  │
  └──► Branch C: Linguistic, Fluency & Semantic Features
          • Speaking rate (WPM/WPS), lexical richness (TTR), word length stats
          • Filler words, immediate/bigram repetitions, sentence structure
          • Subordinators, pronouns, articles, auxiliary verbs
          • Optional LanguageTool rule-based grammar error counts
          • TF-IDF word & char n-grams (fit strictly inside CV folds)
          • Pretrained roberta-base mean-pooled embeddings (768-dim, L2-norm)
                    │
                    ▼
     5-Fold Stratified Cross-Validation (leak-free imputation & scaling)
       • Ridge (Acoustic Baseline)
       • Ridge (Tabular + TF-IDF)
       • Ridge (Multimodal + RoBERTa Embeddings)
       • LightGBM Regressor (Stacked Tabular)
       • CatBoost Regressor (Stacked Tabular)
                    │
                    ▼
     Weighted Ensemble (SLSQP-optimized on OOF RMSE, clipped to [0.0, 5.0])
                    │
                    ▼
     Evaluation (Training RMSE, OOF CV RMSE, MAE, Pearson r) + submission.csv
```

---

## Repository Structure

```text
.
├── grammar_scoring_pipeline.ipynb   # Complete end-to-end notebook (with embedded report)
├── README.md                        # Project overview and usage instructions
└── submission.csv                   # Generated test predictions (216 rows: filename,label)
```

---

## How to Run

### Option 1: Kaggle (Recommended)
1. Upload `Dataset_Final` (containing `train/`, `test/`, `train.csv`, `test.csv`, `sample_submission.csv`) as a private Kaggle Dataset and attach it via **Add Input**.
2. Import `grammar_scoring_pipeline.ipynb` (`File → Import Notebook`).
3. Set **Settings → Accelerator → GPU T4 x2** (or P100).
4. Click **Run All**. All features and Whisper transcripts are cached under `/kaggle/working/cache/`, and `submission.csv` is saved to `/kaggle/working/submission.csv`.

### Option 2: Google Colab
1. Upload `Dataset_Final.zip` to Google Drive (e.g., `MyDrive/Dataset_Final.zip`) or extract it to `/content/Dataset_Final`.
2. Open `grammar_scoring_pipeline.ipynb` in Colab and select **Runtime → Change runtime type → T4 GPU**.
3. If using Drive, uncomment the `drive.mount("/content/drive")` lines in **Section 1**.
4. Click **Run all**.

### Key Configuration Options (Section 2)
- `WHISPER_MODEL_NAME`: Automatically uses `medium.en` on GPU and `base.en` on CPU (can be switched to `large-v3-turbo` on GPU).
- `TEXT_ENCODER_NAME`: Default `roberta-base`.
- `USE_LANGUAGE_TOOL`: Set to `True` to enable rule-based grammar error counting (requires Java).

---

## Evaluation Metrics & Results

> *Update this table with your printed output from Section 10 after running on Colab/Kaggle.*

| Model | Training RMSE *(Compulsory)* | 5-Fold CV RMSE | CV MAE | CV Pearson `r` |
| :--- | :---: | :---: | :---: | :---: |
| `1_Ridge_Acoustic` | 0.7804 | 0.8424 | 0.6724 | 0.7332 |
| `2_Ridge_Tab_TFIDF` | *TBD* | *TBD* | *TBD* | *TBD* |
| `3_Ridge_RoBERTa_MM` | *TBD* | *TBD* | *TBD* | *TBD* |
| `4_LightGBM_Stack` | *TBD* | *TBD* | *TBD* | *TBD* |
| `5_CatBoost_Stack` | *TBD* | *TBD* | *TBD* | *TBD* |
| **`6_Weighted_Ensemble`** | **`TBD`** | **`TBD`** | **`TBD`** | **`TBD`** |

### Visualizations Included in the Notebook
- Training label distribution (0.0–5.0)
- Waveforms & log-mel spectrograms across score levels
- Audio duration, silence ratio, and RMS energy vs. Grammar Score
- Model comparison bar chart (**Training RMSE vs. 5-Fold CV RMSE**)
- Actual vs. Predicted scatter plots (Training & OOF CV) with `y = x` reference line
- OOF residual error distribution histogram
- Top 20 LightGBM feature importances
- Top 10 largest OOF prediction errors with transcript snippets
- Train ground-truth vs. OOF predicted vs. Test predicted density overlay

---

## Potential Future Improvements
- End-to-end 5-fold fine-tuning of `microsoft/deberta-v3-base` / `deberta-v3-large` on Whisper transcripts
- Adding pooled speech embeddings (`facebook/wav2vec2-base` or `microsoft/hubert-base-ls960`)
- Upgrading ASR to `whisper large-v3` for heavily accented speech
- Enabling `USE_LANGUAGE_TOOL = True` for explicit grammatical error-rate features

---

## Requirements
`python >= 3.10`, `torch`, `openai-whisper`, `transformers`, `librosa`, `soundfile`, `scikit-learn`, `lightgbm`, `catboost`, `scipy`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `tqdm`.
