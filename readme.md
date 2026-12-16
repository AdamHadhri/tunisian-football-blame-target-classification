# Tunisian Football Blame Attribution & Automated Fan Pulse Dashboard

A multi-class Natural Language Processing (NLP) pipeline and Streamlit analytics dashboard designed to classify blame targets in Tunisian football YouTube commentary—handling code-switched **Tunisian Arabic (Derja)**, **Modern Standard Arabic (MSA)**, French tactical loanwords, and sarcasm with **zero data leakage**.

The `Clean v3` hybrid architecture combines unsupervised domain Masked Language Modeling (MLM), multimodal Arabic Transformers (`UBC-NLP/MARBERTv2` and `CAMeL-Lab/bert-base-arabic-camelbert-mix`), a 23-feature negation-aware Derja gazetteer, and prior-preserving log-linear pooling to achieve **71.52% test accuracy** (`0.6833` Macro-F1) across 7 classes.

---

## Table of Contents
- [Problem Statement & Target Taxonomy](#problem-statement--target-taxonomy)
- [Dataset & Zero-Leakage Split Strategy](#dataset--zero-leakage-split-strategy)
- [System Architecture (`Clean v3`)](#system-architecture-clean-v3)
- [Benchmark Results](#benchmark-results)
- [Repository Structure](#repository-structure)
- [Installation & Usage](#installation--usage)
- [Streamlit Fan Pulse Dashboard](#streamlit-fan-pulse-dashboard)
- [Author](#author)

---

## Problem Statement & Target Taxonomy

Following disappointing results by the Tunisian national football team, social media comment sections rapidly fill with emotional reactions, technical critiques, and political/institutional blame. Manually tracking public sentiment at scale is infeasible for sports analysts, technical staff, and decision-makers (such as the Tunisian Football Federation and the Ministry of Youth and Sports).

This project automates comment classification into **7 actionable classes**:

| Class | Description | Example Cues (Derja / MSA / French) |
| :--- | :--- | :--- |
| **`players`** | Blame directed at squad effort, attitude, or individual players | `ملاعبيه`, `حنبعل`, `ساسي`, `عابدي`, `قرينتا`, `متخاذل` |
| **`federation`** | Blame directed at the Tunisian Football Federation (FTF) & officials | `جامعه`, `مكتب جامعي`, `جنيح`, `وديع`, `محسوبيه`, `سماسره` |
| **`coach`** | Blame directed at head coach tactics, lineups, and substitutions | `مدرب`, `لموشي`, `رونار`, `تكتيك`, `تغييرات`, `اكسيال`, `صنتينال` |
| **`system`** | Blame directed at national sports infrastructure, governance, and state policy | `دوله`, `وزاره`, `بنيه تحتيه`, `تكوين`, `منظومه`, `بطوله` |
| **`multiple`** | Critiques holding two or more distinct actors simultaneously responsible | Multi-clause critiques combining federation, players, and coach |
| **`positive`** | Supportive, encouraging, or empathetic messages toward the team | `برافو`, `هارد لك`, `بالتوفيق`, `ربي يوفق`, `تحيا تونس` |
| **`unclear`** | Sarcasm, off-topic remarks, prayers, or ambiguous short reactions | Short emotional reactions without an identifiable blame target |

---

## Dataset & Zero-Leakage Split Strategy

- **Raw Corpus:** `1,061` comments (`994` primary comments across 5 YouTube videos covering FTF corruption investigations, the Sweden 1–5 loss, Japan elimination, and post-match analyses, plus `+52` orthography-aligned external `coach` comments). Initial class imbalance ratio was **18.58:1** (`unclear=353` vs. `media=19`).
- **Taxonomy & Rebalancing:**
  - Excluded the rare `media` class (`19` rows, `1.91%`) from supervised targets and retained it strictly as unlabeled text for unsupervised MLM.
  - Sampled `200` `unclear` rows alongside `622` other real rows (`822` base rows) for a stratified 80/20 split: **`657` real training rows** and **`165` unseen test rows (`X_test`)**.
  - Routed the remaining **`153` real `unclear` rows** and **`+52` external `coach` rows** strictly into the training folds (`862` total training rows, `0` overlap with `X_test`), correcting class-prior shifts via exact Bayes log-prior offsets.
- **Unsupervised Domain MLM Pool:** `881` strictly non-test domain comments (`657` train + `153` extra `unclear` + `52` external `coach` + `19` unlabeled `media`).

---

## System Architecture (`Clean v3`)

### 1. Clitic-Aware Derja Normalization & Video Context Injection
- **Video Topic Context (`VIDEO_SPECS`):** Maps source YouTube video IDs into neutral Arabic topical headers for Transformer inputs and 6 one-hot video indicators for tabular models—providing short comments with the same contextual background seen by human annotators without label leakage.
- **Derja Orthography & Typo Canonicalization:** Strips URLs, mentions, elongation (`بببب` $\rightarrow$ `ب`), and diacritics; unifies dialectal letters (`ڨ/گ` $\rightarrow$ `ق`, `پ` $\rightarrow$ `ب`, `چ` $\rightarrow$ `ج`, `ڤ` $\rightarrow$ `ف`); and resolves clitic-attached (`و...`) Tunisian football spelling variants (`اللعبين` / `واللعبين` $\rightarrow$ `لاعبين`, `جنيج` $\rightarrow$ `جنيح`, `المعريفه` $\rightarrow$ `معارف`).

### 2. 23-Feature Negation-Safe Gazetteer (`TunisianFootballGazetteer`)
Extracts **23 structured features** per comment:
- **12 Negation-Aware Domain Signals:** Hit counts and binary indicators across `players`, `federation`, `coach`, `system`, `positive`, and `blame_cues`. Regex exoneration filtering (`NEGATION_EXONERATION_RE`) prevents false positives when a comment explicitly absolves an actor (e.g., *"المشكل موش في المدرب"* / *"The problem is not the coach"*).
- **2 Multi-Actor Signals:** `distinct_actors_mentioned` (`0–4`) and `is_multi_actor`.
- **3 Length Signals:** `log_word_len`, `is_very_short` ($\le 4$ words), and `is_long_rant` ($\ge 25$ words).
- **6 Source-Video Indicators:** One-hot encoding of the source YouTube video context.

### 3. Multimodal Transformers & Prior-Preserving Ensemble
- **Domain-Adapted Encoders:** Runs 3 epochs of unsupervised Masked Language Modeling (`AutoModelForMaskedLM`) on both **`UBC-NLP/MARBERTv2`** and **`CAMeL-Lab/bert-base-arabic-camelbert-mix`**.
- **Multimodal Classification Head (`MultimodalBERTClassifier`):** Fuses `[CLS]` (`768d`) + Masked Mean Pooling (`768d`) + a `32d` GELU projection of the 23 scaled Gazetteer features (`1568d` total) through 5-head Multi-Sample Dropout (`p = 0.1` to `0.5`) with differential learning rates (`2.5e-5` backbone / `1.5e-4` head) and label smoothing (`0.05`).
- **Classical Hybrid Stream (`Classical_v3`):** `FeatureUnion` of Word `(1, 2)` TF-IDF + Character `char_wb` `(3, 5)` TF-IDF + `MaxAbsScaler` Gazetteer feeding a soft-voting ensemble of balanced `LogisticRegression` and calibrated `LinearSVC`.
- **Nested-OOF Meta-Ensemble:** Calibrates temperature ($T^*$) and separate Bayes prior offsets ($\alpha_{\text{unclear}}, \alpha_{\text{coach}}$) on Out-of-Fold logits, combining streams via **Prior-Preserving Log-Linear Pooling** (`0.55 MARBERTv2 + 0.20 CAMeL-BERT-Mix + 0.25 Classical_v3`).

---

## Benchmark Results

Evaluated on the **165 unseen real test comments** (with zero test-set tuning or leakage):

| Model | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
| :--- | :---: | :---: | :---: |
| 1. Baseline: Raw TF-IDF + Vanilla Logistic Regression | 51.52% | 0.4126 | 0.4827 |
| 2. Upgraded Classical `v3` (Video Context + Gazetteer + Full Unclear) | 67.88% | 0.6529 | 0.6731 |
| 3. Standalone 5-Fold `CAMeL-BERT-Mix` (Domain MLM + Multimodal + MSD) | 64.24% | 0.6066 | 0.6345 |
| 4. Standalone 5-Fold `MARBERTv2` (Domain MLM + Multimodal + MSD) | 68.48% | 0.6548 | 0.6761 |
| **5. Final `Clean v3` Ensemble (`MARBERTv2 + CAMeL-BERT-Mix + Classical_v3`)** | **71.52% (118/165)** | **0.6833** | **0.7010** |

### Per-Class Performance (`Clean v3` Final Ensemble)

| Target Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `players` | 0.697 | 0.742 | 0.719 | 31 |
| `federation` | 0.697 | 0.885 | 0.780 | 26 |
| `coach` | 0.600 | 0.750 | 0.667 | 8 |
| `system` | 0.700 | 0.350 | 0.467 | 20 |
| `multiple` | 0.714 | 0.455 | 0.556 | 22 |
| `positive` | 0.824 | 0.778 | 0.800 | 18 |
| `unclear` | 0.729 | 0.875 | 0.795 | 40 |

---

## Repository Structure

```text
├── AdamHadhri_football_comments_blame(MARBERTv2_Clean_v3).ipynb  # Main Clean v3 training & evaluation notebook
├── main_comments_cleaned.csv                                     # Primary 994-row cleaned Tunisian YouTube dataset
├── additionnal_comments_cleaned.csv                              # 52 external orthography-aligned 'coach' comments
├── balanced_874_comments.csv                                     # Rebalanced reference snapshot
├── marbert_clean_v3_model/                                       # Saved Multimodal MARBERTv2 weights & calibration JSON
│   └── ensemble_calibration_v3.json
├── blame_attribution_model_v3.joblib                             # Exported Classical v3 hybrid pipeline
└── fan_pulse_dashboard_output_v3.csv                             # Scored 994-comment dataset with confidence flags & entities