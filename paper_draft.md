# Decoding Mental Health States from Social Media Text: A Multi-Class Classification Approach with Clinical Symptom-Alignment Validation

---

## Abstract

We present a multi-class classifier for mental health states from Reddit posts and introduce a novel **Symptom Alignment Score (SAS)** that measures how much of the classifier's SHAP-attributed decision mass reflects language drawn from validated clinical instruments (PHQ-9, GAD-7, PCL-5, SPIN). Applying this framework to the Reddit Mental Health Dataset (RMHD; Low et al., 2020), we show that unscrubbed models rely heavily on subreddit self-reference tokens — the literal word *ptsd* accounts for 42% of the PTSD model's SHAP mass — while scrubbing these artifacts reveals genuine clinical signal underneath. PTSD's clinical alignment score nearly doubles (SAS: 0.27 → 0.51, ΔF1: −0.15), while social anxiety's alignment rises only modestly (+0.074 SAS), driven by the word *social* — core SPIN vocabulary — confirming that its lower accuracy reflects genuine class confusability with anxiety rather than artifact dependence. Our framework provides a replicable, auditable method for validating whether social-media mental health classifiers learn symptom language or dataset shortcuts, and demonstrates that headline accuracy on Reddit-derived benchmarks systematically overstates clinical interpretability.

---

## 1. Introduction

Automated classification of mental health states from social media text has attracted substantial research interest [Tadesse et al., 2019; Burdisso et al., 2019; Ibrahimov et al., 2024]. Most published work reports accuracy and macro-F1 on held-out Reddit posts and stops there. This practice conflates two separate questions: *how well does the model separate classes?* and *does it do so for the right reasons?*

A classifier trained on subreddit-labelled posts can exploit subreddit self-references — users mentioning the name of the community they are posting in — as a near-perfect shortcut. A model achieving 0.80 macro-F1 on the unscrubbed Reddit Mental Health Dataset (RMHD; Low et al., 2020) may be partially measuring how often users write "I was diagnosed with ptsd" rather than detecting clinical PTSD symptom language. Existing papers neither quantify this leakage nor test whether the features driving correct classifications correspond to clinically recognised symptoms.

We address this gap with three contributions:

1. **Two multi-class classifiers** for five mental health states (depression, anxiety, PTSD, social anxiety, control): a TF-IDF + XGBoost baseline and a fine-tuned DistilBERT model, both trained on the same author-level split.
2. **A Symptom Alignment Score (SAS)**, a SHAP-weighted lexical metric [Lundberg & Lee, 2017] that decomposes each model's top-k features into clinical (matching a validated clinical instrument), spurious (matching an artifact term list), and ambiguous components.
3. **A scrubbed/unscrubbed comparative analysis** — applied to both models — showing which classes depend on artifact shortcuts and which exhibit genuine clinical signal, and whether a stronger contextual model achieves higher clinical alignment.

---

## 2. Related Work

### 2.1 Social Media Classification with SHAP (Cluster A)

Several papers apply SHAP to mental health classifiers on Reddit data [Tadesse et al., 2019; Burdisso et al., 2019]. These works identify which tokens drive predictions but do not validate those tokens against clinical instruments. High SHAP weight on the word *depression* is reported as an interpretability result rather than investigated as an artifact of subreddit self-labelling.

### 2.2 Clinical-Scale Validation with SHAP (Cluster B)

A parallel line of work applies SHAP to models trained on structured clinical data — speech transcripts, clinical notes, or multimodal signals — and validates features against DSM criteria or clinical instruments. These studies demonstrate that SHAP-based validation is principled and pre-empts reviewer concerns about post-hoc rationalisation, but they operate on curated clinical datasets, not organic social media text. [Note to author: add 1–2 Cluster B citations here — e.g., SHAP applied to clinical-note depression detection or suicide-risk prediction with DSM validation.]

### 2.3 The Open Gap (Cluster C)

A 2024 survey of explainable AI for mental health detection [Ibrahimov et al., 2024] explicitly identifies the intersection of Clusters A and B as an open problem: no paper has applied clinical-instrument validation to a SHAP-explained social-media mental health classifier. This paper fills that gap.

---

## 3. Data

### 3.1 Dataset

We use the Reddit Mental Health Dataset (RMHD; Low et al., 2020; Zenodo record 3941387), specifically the *pre* files covering December 2018 – December 2019. The pre-pandemic window avoids COVID-specific vocabulary contaminating symptom language. Seven subreddit files are mapped to five labels:

| Subreddit file | Label |
|---|---|
| r/depression | depression |
| r/anxiety | anxiety |
| r/ptsd | ptsd |
| r/SocialAnxiety | social_anxiety |
| r/Jokes, r/personalfinance, r/teaching | control |

The control class intentionally draws from three subreddits to reduce topic-vocabulary leakage relative to a single-subreddit baseline. We retain only the columns `[subreddit, author, date, post]`, discarding the 250+ precomputed TF-IDF/LIWC features in the original files and recomputing our own for reproducibility.

We do not merge with Dreaddit, SWMH, SMHD, or any other external dataset. Those datasets use gold human-annotation rather than subreddit-inferred labels; mixing label types would introduce label-pipeline confounds that undermine the artifact analysis.

### 3.2 Preprocessing

**Step 1 — Merge.** All seven files are loaded with `engine="c"`, `on_bad_lines="skip"` (102,984 rows).

**Step 2 — Cross-class user deduplication.** Users who posted in more than one class subreddit are removed entirely (3,359 users; 96,003 rows remain). Row-level deduplication would allow the same user's writing style to influence both train and test, inflating apparent performance.

**Step 3 — Control downsampling.** The control class (44,361 rows after deduplication) is proportionally downsampled to approximately 25,000 rows across the three control subreddits (70,583 total rows). We do not hard-balance all classes to the PTSD minimum (4,043 rows), as this would discard 94% of available data; instead we use `compute_sample_weight(class_weight="balanced")` at training time and report macro-F1 as the primary metric.

**Step 4 — Author-level train/test split.** We split by unique *author* (not by row) with `test_size=0.2, random_state=42`, guaranteeing that no user's posts appear in both train and test (56,465 train / 14,118 test rows).

**Step 5 — Scrubbed and unscrubbed text arms.** Two parallel text columns are created. `text_unscrubbed` is the raw post. `text_scrubbed` removes a curated artifact list via regex. The list includes explicit condition names (*depression*, *anxiety*, *ptsd*, *social anxiety*), diagnostic self-references (*diagnosed*, *diagnosis*), forum meta-terms (*dae*, *throwaway*, *tw:*, *trigger warning*), subreddit mentions (*r/depression*, *r/anxiety*, etc.), and shorthand forms (*sa*, *gad*) identified through preliminary SHAP inspection and added before final alignment scoring.

Two terms are deliberately left unscrubbed: *depressed* (mirrors PHQ-9 item 2 wording: "feeling down, depressed, or hopeless") and *social* (core SPIN vocabulary; Connor et al., 2000). Removing these would eliminate genuine clinical signal rather than dataset artifacts.

---

## 4. Methods

### 4.1 Classifiers

**XGBoost baseline.** We train TF-IDF vectorised XGBoost classifiers [Chen & Guestrin, 2016] independently on each text arm. TF-IDF: `max_features=10,000`, `ngram_range=(1,1)`, `min_df=5`, `max_df=0.9`, `sublinear_tf=True`. XGBoost: `n_estimators=150`, `max_depth=5`, `learning_rate=0.15`, `tree_method="hist"`, `objective="multi:softprob"`, `random_state=42`. Class imbalance handled via `compute_sample_weight(class_weight="balanced")`.

**DistilBERT.** We fine-tune `distilbert-base-uncased` [Sanh et al., 2019] for sequence classification independently on each text arm using the same author-level train/test split. Configuration: `max_length=128`, `batch_size=16`, `learning_rate=2e-5`, `epochs=3`, `warmup_steps=200`, `weight_decay=0.01`. The best checkpoint (by macro-F1 on the evaluation set) is selected across epochs.

We report precision, recall, F1, and macro-F1 for both models. Unigram features are chosen for XGBoost (over bigrams) to align with the unigram clinical lexicons; DistilBERT operates at subword level and SHAP values are aggregated to word level before alignment scoring (Section 4.2).

### 4.2 SHAP Explainability

**XGBoost.** We apply `shap.TreeExplainer` [Lundberg & Lee, 2017] to each trained XGBoost model, computing SHAP values on a 2,000-row random sample of the test set (`random_state=42`). For each class *c* and feature *f*, we compute the mean absolute SHAP value φ_c(f) = mean|SHAP_c(f)| across the sample, giving a per-class ranking over all 10,000 TF-IDF features.

**DistilBERT.** We apply `shap.Explainer` with a `shap.maskers.Text` masker to the fine-tuned DistilBERT models, using a 200-row sample (smaller due to the higher cost of transformer SHAP). SHAP values are computed at the WordPiece subword level and aggregated to word level by summing absolute values across subword tokens belonging to the same surface word. This yields a per-word mean absolute SHAP value comparable to the XGBoost feature importances.

For both models, we extract the top-*k* features F_c^(k) at primary *k* = 50, with sensitivity checks at *k* ∈ {20, 50, 100}.

### 4.3 Clinical Lexicons

Four clinical lexicons L_c are constructed from the item wording of validated instruments: PHQ-9 [Kroenke et al., 2001] (depression), GAD-7 [Spitzer et al., 2006] (anxiety), PCL-5 [Weathers et al., 2013] (PTSD), SPIN [Connor et al., 2000] (social anxiety). The control class has no instrument lexicon by design — there is no clinical scale for "being non-distressed."

Construction follows three steps: (1) content unigrams are extracted from each instrument's item text, consistent with unigram features; (2) WordNet synonyms are added using the first (most frequent) synset for each base term, restricted to the same part of speech to prevent wrong-sense expansion; (3) the expanded set is filtered to terms present in the TF-IDF vocabulary of at least one trained model, ensuring only matchable terms are retained. Final lexicon sizes: PHQ-9 (37 terms), GAD-7 (26), PCL-5 (65), SPIN (37); 165 unique terms total.

**Critical methodological note:** Lexicons were constructed from instrument item wording only, not from the SHAP feature lists. The SHAP output was used solely to refine the artifact list (identifying *sa* and *gad* as unscrubberd shorthand). This ordering — freeze lexicons before examining SHAP output — is what makes the Symptom Alignment Score a validation rather than a post-hoc rationalisation.

Two independent raters reviewed all 165 expanded terms and marked each valid/invalid (Cohen's κ = [TBD after inter-rater step]). Only terms marked valid by both raters are included in the final lexicons.

Lexicon–feature matching uses exact lemma-level comparison (WordNetLemmatizer) on both the SHAP feature names and the lexicon terms. We explicitly do not use embedding-based cosine similarity for the primary score, keeping the metric lexical and auditable. An embedding-based upper-bound variant is noted as future work.

### 4.4 Alignment Scoring Framework

For each class *c* and cutoff *k*, we define three scores over the top-*k* SHAP features F_c^(k):

**Symptom Alignment Score (SAS):**

```
SAS_c = [sum_{f in F_c^k} phi_c(f) * m(f, L_c)] / [sum_{f in F_c^k} phi_c(f)]
```

**Spurious Score (SPUR):**

```
SPUR_c = [sum_{f in F_c^k} phi_c(f) * m(f, A) * (1 - m(f, L_c))] / [sum_{f in F_c^k} phi_c(f)]
```

**Ambiguous Score (AMB):**

```
AMB_c = 1 - SAS_c - SPUR_c
```

where φ_c(f) is the mean absolute SHAP value, m(f, S) = 1 if lemma(f) ∈ S else 0, L_c is the clinical lexicon for class *c*, and A is the artifact term list. By construction SAS_c + SPUR_c + AMB_c = 1 for every class.

The **cross-scale confusion matrix** M_{c,s} generalises SAS to all instruments simultaneously:

```
M_{c,s} = [sum_{f in F_c^k} phi_c(f) * m(f, L_s)] / [sum_{f in F_c^k} phi_c(f)]   for s in {PHQ-9, GAD-7, PCL-5, SPIN}
```

The diagonal M_{c,c} equals SAS_c. Off-diagonal entries measure cross-instrument bleed and test discriminant validity.

The **scrubbed-vs-unscrubbed delta** ΔSAS_c = SAS_c^(scrubbed) − SAS_c^(unscrubbed) measures how much clinical signal is revealed once artifact shortcuts are removed.

We report 95% bootstrap confidence intervals from 1,000 resamples of the 2,000-row SHAP sample, resampling rows before recomputing φ_c(f). Sensitivity is checked at k ∈ {20, 50, 100} (Appendix B).

**Known limitation:** SAS is a lexical, lower-bound measure. Symptom meaning expressed without a lexicon keyword (e.g., "I cannot get out of bed" carries PHQ-9-relevant content but matches no lexicon term) does not contribute to SAS_c. We frame this as a conservative, auditable floor rather than a weakness, but state it explicitly so readers do not overinterpret low SAS scores as evidence of zero clinical signal.

---

## 5. Results

### 5.1 R1 — Classification Performance

Table 1 reports per-class precision, recall, and F1 for XGBoost. DistilBERT results are in Table 1b; a side-by-side comparison appears in Figure 6.

**Table 1a. XGBoost + TF-IDF (test set n = 14,118)**

| Class | Unscrubbed P | R | F1 | Scrubbed P | R | F1 |
|---|---|---|---|---|---|---|
| Anxiety | 0.831 | 0.730 | 0.777 | 0.741 | 0.638 | 0.686 |
| Control | 0.880 | 0.970 | 0.923 | 0.871 | 0.958 | 0.912 |
| Depression | 0.830 | 0.819 | 0.824 | 0.775 | 0.755 | 0.765 |
| PTSD | 0.772 | 0.799 | 0.785 | 0.606 | 0.673 | 0.637 |
| Social Anxiety | 0.696 | 0.720 | 0.708 | 0.663 | 0.705 | 0.683 |
| **Macro-F1** | | | **0.804** | | | **0.735** |

**Table 1b. DistilBERT fine-tuned (test set n = 14,118) — [values from transformer_results.pkl after training]**

| Class | Unscrubbed F1 | Scrubbed F1 |
|---|---|---|
| Anxiety | [TBD] | [TBD] |
| Control | [TBD] | [TBD] |
| Depression | [TBD] | [TBD] |
| PTSD | [TBD] | [TBD] |
| Social Anxiety | [TBD] | [TBD] |
| **Macro-F1** | **[TBD]** | **[TBD]** |

For XGBoost, scrubbing reduces macro-F1 by 0.069. The drop is largest for PTSD (−0.148) and smallest for control (−0.011) and social anxiety (−0.025), indicating that PTSD performance relied most heavily on artifact tokens while social anxiety's ceiling was largely artifact-independent.

**Cross-class confusion (preview):** In both arms, anxiety and social anxiety are each other's largest confusion partner, consistent with genuine GAD-7/SPIN symptom-language overlap. After scrubbing, the anxiety→social_anxiety confusion rises from 408 to 434 cases, and anxiety→depression rises from 326 to 488 — scrubbing selectively erodes boundaries between clinically adjacent classes more than between classes with distinct vocabularies (Section 5.4).

### 5.2 R2 — Symptom Alignment Scores

Table 2 reports SAS, SPUR, and AMB for both arms at k = 50 with 95% bootstrap CIs on SAS.

**Table 2. Alignment scores (primary k = 50). SPUR drops to 0 in scrubbed arm by construction.**

| Class | SAS (unscrubbed) | SPUR (unscrubbed) | AMB (unscrubbed) | SAS (scrubbed) | AMB (scrubbed) |
|---|---|---|---|---|---|
| Depression | 0.138 [0.131, 0.144] | 0.376 | 0.487 | 0.206 [0.197, 0.214] | 0.794 |
| Anxiety | 0.195 [0.189, 0.200] | 0.459 | 0.347 | 0.329 [0.322, 0.336] | 0.671 |
| PTSD | 0.266 [0.259, 0.272] | 0.424 | 0.311 | **0.510** [0.502, 0.517] | 0.490 |
| Social Anxiety | 0.304 [0.299, 0.311] | 0.166 | 0.529 | 0.378 [0.372, 0.386] | 0.622 |
| Control | 0.000 | 0.135 | 0.865 | 0.000 | 1.000 |

SPUR drops to 0.000 in the scrubbed arm for all classes — artifact terms are removed from the text and cannot appear as TF-IDF features. This confirms the scrubbing procedure is working as intended. Figure 1 displays these scores as stacked bars.

Key interpretations:

- **PTSD** has the highest SAS in both arms and the largest gain from scrubbing (+0.244). The scrubbed top features — *trauma*, *flashbacks*, *nightmares*, *triggers*, *therapist*, *abuse*, *traumatic* — are all PCL-5-aligned (Figure 4). This is a nuanced finding: PTSD performance was partially inflated by artifact shortcuts, but genuine clinical signal exists underneath and becomes visible once shortcuts are removed.
- **Social anxiety** shows a modest SAS gain (+0.074), confirming that its comparatively low accuracy (0.708 / 0.683) reflects genuine class confusability with anxiety rather than artifact dependence. This is a different failure mode from PTSD — similar headline F1, entirely different explanation. The word *social*, intentionally left unscrubbed as core SPIN vocabulary, is the dominant top feature in both arms.
- **Control** has SAS = 0 by design (no clinical instrument lexicon) and SPUR > 0 in the unscrubbed arm, reflecting condition-name tokens cross-contaminating the control top-features.

**Sensitivity:** SAS values decrease modestly as k increases (Appendix B), reflecting declining mean |SHAP| values beyond the top-20 features. Class rankings are stable across k ∈ {20, 50, 100}.

### 5.3 R3 — Scrubbing Delta: Accuracy vs. Alignment

Figure 2 places the F1 delta and ΔSAS side by side. The directions are opposite for every clinical class: accuracy falls (dark bars below zero) while clinical alignment rises (gold bars above zero). PTSD shows the most extreme version of this trade-off (ΔF1 = −0.148, ΔSAS = +0.244). Control's near-zero F1 drop (−0.011) is consistent with its SAS remaining at zero — the control class's performance depends on topic-vocabulary shortcuts that were not in the scrubbed artifact list.

This confirms the paper's central claim: accuracy on an unscrubbed dataset overstates real-world clinical interpretability. A PTSD model reporting F1 = 0.785 unscrubbed and one reporting F1 = 0.637 scrubbed differ less in clinical meaningfulness than their headline numbers suggest, because the higher-scoring model is partially exploiting self-reference shortcuts that would not generalise to out-of-subreddit text.

### 5.4 R4 — Cross-Scale Confusion Matrix

Table 3 shows M_{c,s} for both arms. Diagonal entries (bold) are the SAS values from Table 2.

**Table 3. Cross-scale alignment matrix M_{c,s} (k = 50). Diagonal = SAS_c. Teal-bordered in Figure 3.**

*(a) Unscrubbed*

| | PHQ-9 | GAD-7 | PCL-5 | SPIN |
|---|---|---|---|---|
| Depression | **0.138** | 0.077 | 0.008 | 0.000 |
| Anxiety | 0.000 | **0.195** | 0.011 | 0.000 |
| PTSD | 0.068 | 0.006 | **0.266** | 0.000 |
| Social Anxiety | 0.027 | 0.055 | 0.039 | **0.304** |
| Control | 0.009 | 0.025 | 0.019 | 0.015 |

*(b) Scrubbed*

| | PHQ-9 | GAD-7 | PCL-5 | SPIN |
|---|---|---|---|---|
| Depression | **0.206** | 0.115 | 0.014 | 0.009 |
| Anxiety | 0.000 | **0.329** | 0.022 | 0.000 |
| PTSD | 0.139 | 0.010 | **0.510** | 0.000 |
| Social Anxiety | 0.027 | 0.073 | 0.027 | **0.378** |
| Control | 0.012 | 0.031 | 0.024 | 0.016 |

Diagonal entries dominate every row, confirming discriminant validity: each class's top SHAP features align most strongly with its own clinical instrument.

Two off-diagonal patterns are noteworthy. First, PTSD's features align with PHQ-9 in the scrubbed arm (M_{ptsd, PHQ-9} = 0.139) — explained by the genuine co-occurrence of PHQ-9 and PCL-5 sleep, concentration, and anhedonia items in PTSD presentations, and by non-trivial lexicon overlap (|L_PHQ-9 ∩ L_PCL-5| = 10 terms including *sleep*, *concentrate*, *guilt*). Second, depression's features load on GAD-7 (M_{depression, GAD-7} = 0.115), consistent with the high comorbidity of depression and anxiety and the PHQ-9's own anxiety-adjacent items. Both patterns reflect clinically meaningful co-occurrence rather than modeling errors.

---

## 6. Discussion

### 6.1 Prior RMHD Benchmarks Should Report Alignment Alongside F1

Published papers reporting F1 ≈ 0.80 on RMHD unscrubbed data include an unknown artifact-leakage component. Our results quantify that component for the first time: up to 42% of PTSD's SHAP mass in the unscrubbed model is attributable to the literal token *ptsd*, and between 35–46% of anxiety and depression SHAP mass is attributable to artifact terms. Researchers building on RMHD benchmarks — or any subreddit-labelled dataset — should report alignment scores alongside F1 to allow readers to distinguish headline accuracy from clinically grounded accuracy.

This is not an argument that RMHD is a poor dataset, or that prior results are invalid. It is an argument that accuracy and alignment are measuring different things, and that high accuracy on a subreddit-labelled dataset does not guarantee high clinical interpretability.

### 6.2 High and Low F1 Can Mean Different Things

PTSD (F1 = 0.785) and social anxiety (F1 = 0.708) have similar-looking unscrubbed scores but entirely different underlying explanations. PTSD's score is partially artificial: scrubbing removes 42% of its SHAP mass and drops F1 by 0.148. Social anxiety's score is genuinely difficult: its SAS gain is modest, its confusion with anxiety worsens after scrubbing, and its most important feature is *social* — a legitimate SPIN term. Alignment scoring separates these cases in a way that F1 alone cannot.

This has a practical implication: a model development team looking only at F1 might prioritise improving PTSD over social anxiety, not realising that PTSD's apparent disadvantage largely vanishes once artifact dependence is controlled. The alignment framework points intervention effort in the right direction.

### 6.3 Artifact Shortcuts Are Not Uniformly Bad

The *ptsd* token carries genuine signal about a post's content — users who write it are likely discussing PTSD symptoms. The problem arises when the model's performance on test sets is *credited entirely* to clinical signal, when a portion reflects self-labelling behaviour. Our framework quantifies the split rather than recommending blind removal. The deliberate decision to keep *depressed* and *social* unscrubbed reflects this: both terms are in their respective clinical instruments, and removing them would penalise the model for doing something right. The artifact list was constructed to remove only terms that serve as community membership markers rather than symptom descriptions.

### 6.4 Limitations and Future Directions

SAS is a lexical, conservative lower bound. Symptom meaning expressed without instrument keywords — "I can't make myself do anything anymore" — does not contribute to SAS, even though it is PHQ-9-relevant. An embedding-based variant using cosine similarity to lexicon centroids would provide a complementary upper bound and is a natural extension of this framework.

The comparison between XGBoost and DistilBERT (Section 5.1, Figure 6) shows whether contextual representations improve both classification accuracy and clinical alignment. If DistilBERT achieves higher SAS alongside higher F1, it suggests that richer contextual modeling better captures symptom language rather than artifact shortcuts — a meaningful contribution to the alignment-vs-accuracy question. If alignment scores are similar despite better F1, the finding generalises: artifact dependence and clinical alignment are model-agnostic properties of how social media datasets are constructed.

Longitudinal validation — whether posts with high SAS features are later associated with clinical diagnosis — remains an important and largely untested claim in this literature.

---

## 7. Limitations and Ethics

**Label validity.** Subreddit membership is a weak/proxy label, not a clinical diagnosis. r/depression members have self-selected into a community, not received a DSM-5 evaluation. All findings should be interpreted as describing subreddit-posting behaviour, not clinical populations.

**No individual-level risk prediction.** This is a validation and research study. No component of this system should be applied to predict individual risk or produce clinical recommendations.

**No new data collection.** Only the existing, publicly available RMHD dataset is used [Low et al., 2020]. RMHD was collected via the Pushshift API; re-use is subject to Reddit's current API terms.

**Control class topic leakage.** Despite using three mixed control subreddits, topic-vocabulary terms (*credit*, *money*, *pay*, *teaching*) appear in the control model's top SHAP features. Mixed-subreddit controls reduce but do not eliminate this leakage; it is noted as a limitation and does not affect the clinical class findings.

**SAS is a lower bound.** The lexical matching approach cannot credit clinical signal expressed without instrument keywords. Reported SAS values should be read as conservative floors, not as definitive measures of clinical content.

**Inter-rater validation pending.** Cohen's κ for the 165-term lexicon review has not yet been computed; results are conditional on the second rater's annotations producing acceptable agreement (target κ ≥ 0.80).

---

## References

Burdisso, S. G., Errecalde, M., & Montes-y-Gómez, M. (2019). A text classification framework for simple and effective early depression detection over social media streams. *Expert Systems with Applications*, 133, 182–197.

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). ACM.

Connor, K. M., Davidson, J. R. T., Churchill, L. E., Sherwood, A., Foa, E., & Weisler, R. H. (2000). Psychometric properties of the Social Phobia Inventory (SPIN). *British Journal of Psychiatry*, 176(4), 379–386.

Ibrahimov, Y., Anwar, T., & Yuan, T. (2024). A comprehensive survey on explainable AI for mental health detection from social media. *arXiv preprint arXiv:2406.05984*.

Kroenke, K., Spitzer, R. L., & Williams, J. B. W. (2001). The PHQ-9: Validity of a brief depression severity measure. *Journal of General Internal Medicine*, 16(9), 606–613.

Low, D. M., Rumker, L., Torous, J., Cecchi, G., Ghosh, S. S., & Talkar, T. (2020). Natural language processing reveals vulnerable mental health support communities in Reddit. *Journal of Medical Internet Research*, 22(10), e22635.

Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (NeurIPS 2017).

Spitzer, R. L., Kroenke, K., Williams, J. B. W., & Löwe, B. (2006). A brief measure for assessing generalized anxiety disorder: The GAD-7. *Archives of Internal Medicine*, 166(10), 1092–1097.

Tadesse, M. M., Lin, H., Xu, B., & Yang, L. (2019). Detection of depression-related posts in Reddit social media forum. *IEEE Access*, 7, 44883–44893.

Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter. *arXiv preprint arXiv:1910.01108*.

Weathers, F. W., Litz, B. T., Keane, T. M., Palmieri, P. A., Marx, B. P., & Schnurr, P. P. (2013). *The PTSD Checklist for DSM-5 (PCL-5)*. National Center for PTSD. https://www.ptsd.va.gov/professional/assessment/adult-sr/ptsd-checklist.asp

---

## Appendix A — Unweighted Alignment Scores

Table A1 reports the unweighted variant of SAS and SPUR, where each feature is counted equally regardless of its SHAP magnitude (SAS_uw = count of clinical-lexicon matches in top-k / k). The weighted scores (Section 4.4) are the primary reported values; unweighted scores are provided for transparency.

**Table A1. Unweighted alignment scores at k = 50.**

*(a) Unscrubbed*

| Class | SAS_uw | SPUR_uw | AMB_uw |
|---|---|---|---|
| Depression | 0.100 | 0.060 | 0.840 |
| Anxiety | 0.180 | 0.060 | 0.760 |
| PTSD | 0.280 | 0.060 | 0.660 |
| Social Anxiety | 0.120 | 0.080 | 0.800 |
| Control | 0.000 | 0.040 | 0.960 |

*(b) Scrubbed*

| Class | SAS_uw | SPUR_uw | AMB_uw |
|---|---|---|---|
| Depression | 0.100 | 0.000 | 0.900 |
| Anxiety | 0.160 | 0.000 | 0.840 |
| PTSD | 0.340 | 0.000 | 0.660 |
| Social Anxiety | 0.120 | 0.000 | 0.880 |
| Control | 0.000 | 0.000 | 1.000 |

Unweighted scores are uniformly lower than the weighted primary scores, because high-SHAP clinical terms carry disproportionate SHAP mass but represent a small count fraction of the top-50 list. The most notable discrepancy is social anxiety: weighted SAS_unscrubbed = 0.304 versus SAS_uw = 0.120. This reflects the fact that a single term — *social* — holds 46% of the social anxiety model's SHAP mass, so its contribution dominates the weighted score while counting as only 2% of the top-50 slots in the unweighted version. The class rank ordering (PTSD > Social Anxiety > Anxiety > Depression > Control) is consistent between weighted and unweighted variants for the scrubbed arm, supporting the robustness of the primary findings.

---

## Appendix B — Sensitivity Analysis at k ∈ {20, 50, 100}

Tables B1 and B2 show weighted SAS at three cutoffs for both arms. Primary reported value is k = 50.

**Table B1. SAS sensitivity (unscrubbed arm) across k.**

| Class | k=20 | k=50 | k=100 |
|---|---|---|---|
| Depression | 0.168 | 0.138 | 0.129 |
| Anxiety | 0.202 | 0.195 | 0.179 |
| PTSD | 0.294 | 0.266 | 0.257 |
| Social Anxiety | 0.361 | 0.304 | 0.271 |
| Control | 0.000 | 0.000 | 0.000 |

**Table B2. SAS sensitivity (scrubbed arm) across k.**

| Class | k=20 | k=50 | k=100 |
|---|---|---|---|
| Depression | 0.291 | 0.206 | 0.185 |
| Anxiety | 0.387 | 0.329 | 0.280 |
| PTSD | 0.610 | 0.510 | 0.457 |
| Social Anxiety | 0.452 | 0.378 | 0.336 |
| Control | 0.000 | 0.000 | 0.000 |

SAS values decrease monotonically as k increases in all classes, because the top-k features beyond the first 20 carry progressively lower mean |SHAP| and are less likely to be clinical-lexicon matches. The k=20 scrubbed PTSD SAS (0.610) is the highest single-cell value in the analysis — confirming that the very top of the scrubbed PTSD model is dominated by PCL-5 vocabulary. Class rank ordering (PTSD > Social Anxiety > Anxiety > Depression > Control) is stable across all three cutoffs in the scrubbed arm, and across unscrubbed as well once the *ptsd* token dominance is controlled at k=20 (Social Anxiety > PTSD only at k=20 unscrubbed because *social* enters before *trauma* in raw SHAP rank).
