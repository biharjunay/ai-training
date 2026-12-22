# Project Goals, Dataset Mapping, and Expected Results

> Repository: `biharjunay/ai-training`  
> Working branch: `analysis/ml-notebook-improvements`  
> Document purpose: define the project objectives, map each objective to its source dataset and notebook, record the latest available results, and describe the expected deliverables and acceptance criteria.
>
> **Important:** This document records the latest outputs currently saved in the notebooks. Results may change when the notebooks are rerun with updated data, code, or random seeds. The 70% classification accuracy goal is an experimental target, not a guaranteed outcome.

---

## 1. Overall project goals

This project uses Mobile Legends match, hero, and team statistics to practice and compare three core machine-learning tasks:

1. **Classification:** predict whether the Blue or Red side wins a match using information available before the match.
2. **Clustering — Heroes:** group heroes with similar pick/ban usage patterns.
3. **Clustering — Teams:** group teams with similar competitive/statistical profiles.

The project should demonstrate a complete and defensible ML workflow: data validation, exploratory analysis, feature engineering, preprocessing, model training, evaluation, interpretation, and export of useful results.

### Goals at a glance

| ID | Goal | ML task | Main notebook | Source dataset | Expected deliverable |
|---|---|---|---|---|---|
| G-01 | Predict match winner (Blue/Red) | Binary classification | `main.ipynb` | `Match.csv` | Evaluated model, metrics, confusion matrix, ROC/PR analysis |
| G-02 | Find groups of heroes with similar usage | Clustering | `clustering.ipynb` | `Heroes.csv` | Hero cluster assignments, profiles, K evaluation |
| G-03 | Find groups of teams with similar performance profiles | Clustering | `clustering.ipynb` | `Team.csv` | Team cluster assignments, profiles, K evaluation |
| G-04 | Make the analysis reproducible and explainable | Data analysis / documentation | Both notebooks + Markdown files | All three CSV files | Audited datasets, documented methodology, saved outputs |

---

## 2. Dataset inventory and mapping

### 2.1 `Match.csv` — classification

**Purpose:** train a model to predict the winning side from pre-match information.

- Current inspected shape: **442 rows × 28 columns**.
- Target: binary outcome derived from `win_team`.
  - `0` = Red wins.
  - `1` = Blue wins.
- Class distribution from the latest notebook execution:
  - Red wins: 213 matches (48.2%).
  - Blue wins: 229 matches (51.8%).

Important column groups:

| Column(s) | Meaning | Use |
|---|---|---|
| `blue`, `red` | Competing team identifiers | Predictors |
| `pick_blue_1..5`, `pick_red_1..5` | Hero picks for each side | Predictors |
| `ban_blue_1..5`, `ban_red_1..5` | Hero bans for each side | Predictors |
| `win_team` | Winning side/team | Target source only; never a predictor |
| `win` | Winner label | Consistency check only; never a predictor |
| `mvp` | Post-match MVP | Exclude: post-match information |
| `time(minutes)` | Actual match duration | Exclude: unavailable before match outcome |
| `date`, `game` | Date and game index | Keep for data audit/time ordering; do not use as predictors by default |

**Leakage rule:** the model must only receive information available before the match. In particular, `win`, `win_team`, `mvp`, and `time(minutes)` must not enter the feature matrix.

**Current date-quality issue:** the latest notebook run parsed only 231/442 date values (52.3%), with 26 unique parsed dates and 211 unparsed rows. The current date parser uses `dayfirst=True`; inspect the raw date formats before relying on chronological validation. Do not claim that a time-based split is valid until this is resolved.

### 2.2 `Heroes.csv` — hero clustering

**Purpose:** group heroes based on their usage or draft-related statistics.

- The current notebook analysis contains **89 active heroes**.
- Hero names are entity labels; numeric usage/statistical features drive clustering.
- The output should help describe groups such as frequently picked, frequently banned, less-used, or otherwise similar heroes. These labels must be based on the actual cluster profiles rather than assumed in advance.

### 2.3 `Team.csv` — team clustering

**Purpose:** group teams based on their statistical and competitive profiles.

The current notebook uses five numeric features:

| Feature | Interpretation |
|---|---|
| `win_rate` | Team win rate |
| `avg_kda` | Average KDA |
| `avg_game_time_min` | Average match duration, converted to minutes |
| `first_blood_rate` | First-blood rate |
| `hero_pool` | Hero pool size |

- Current inspected analysis: **22 teams**.
- Team name is an identifier for interpretation, not a clustering feature.
- Cluster IDs are arbitrary labels, not rankings of team strength.

---

## 3. Goal G-01 — Match winner classification

### Objective

Build and evaluate a binary classifier that predicts the winner (Blue or Red) using team identity and draft information.

### Planned workflow

1. Validate the dataset, target labels, missing values, duplicates, and class balance.
2. Normalize team/hero categories and known hero aliases.
3. Canonicalize pick and ban collections so that arbitrary slot order does not create artificial differences.
4. Compare feature groups:
   - **Team-only:** team identities.
   - **Draft-only:** hero picks and bans.
   - **Team + Draft:** combined information.
5. Put imputation, one-hot encoding, scaling, and model fitting inside a scikit-learn Pipeline to avoid preprocessing leakage.
6. Compare a Dummy baseline with Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, and SVM (RBF).
7. Tune hyperparameters only inside the training data using nested cross-validation.
8. Keep a holdout test set isolated from model selection and tuning.
9. Evaluate using accuracy, balanced accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and generalization gap.
10. Investigate chronological validation after fixing date parsing and verifying match order.

### Current implementation

- Train/test split: stratified 80/20.
- Current split size: 353 training rows and 89 test rows.
- Current cross-validation configuration: 3 outer folds and 3 inner folds, selected to reduce runtime.
- Model tuning and preprocessing are performed through pipelines.
- Progress messages are printed during ablation, K sweep, and nested model evaluation.

### Latest observed results

The following values are from the latest saved execution of `main.ipynb` on this branch.

**Ablation study — mean cross-validation accuracy**

| Feature group | Model | Accuracy |
|---|---|---:|
| Team-only | SVM RBF | 55.81% |
| Team-only | KNN | 54.66% |
| Team-only | Logistic Regression | 54.11% |
| Draft-only | KNN | 52.40% |
| Team + Draft | Logistic Regression | 50.72% |
| Team + Draft | KNN | 49.85% |
| Draft-only | Logistic Regression | 49.85% |
| Team + Draft | SVM RBF | 49.30% |
| Draft-only | SVM RBF | 49.01% |

**Nested cross-validation model comparison**

| Model | Accuracy mean | ROC-AUC mean | F1 mean |
|---|---:|---:|---:|
| Dummy baseline | 51.84% | 0.5000 | 0.6828 |
| Logistic Regression | 50.72% | 0.5139 | 0.5116 |
| KNN (tuned) | 49.85% | 0.5605 | 0.2039 |
| Decision Tree | 49.84% | 0.4958 | 0.4462 |
| SVM (RBF) | 47.88% | 0.4955 | 0.5342 |
| Extra Trees | 49.85% | 0.4861 | 0.4834 |
| Random Forest | 47.03% | 0.4774 | 0.4374 |

**Holdout test — selected KNN model**

| Metric | Result |
|---|---:|
| Accuracy | 48.31% |
| Balanced accuracy | 49.92% |
| Precision | 50.00% |
| Recall | 2.17% |
| F1-score | 4.17% |
| ROC-AUC | 0.4105 |

The Dummy baseline achieved 51.69% holdout accuracy and 0.6815 F1-score. The selected KNN therefore does **not** currently provide a useful final classifier. Its Blue-class recall is only 2.17%, meaning it almost always predicts Red.

### Expected result and acceptance criteria

**Primary project target:** aim for at least **70% holdout accuracy**, provided it can be achieved through valid features and leakage-free evaluation.

This target is not a reason to manipulate the split, tune against the test set, or include post-match information. A model should only be considered successful when it:

- Beats the Dummy baseline on untouched holdout data.
- Shows meaningful performance across more than one metric, not accuracy alone.
- Has reasonable recall and precision for both classes.
- Does not exhibit an extreme train-validation generalization gap.
- Produces reproducible results under the documented split and random seed.
- Is evaluated with a chronological split as an additional generalization check once dates are trustworthy.

**Next classification work**

- [ ] Investigate why KNN predicts almost exclusively Red on the holdout set.
- [ ] Inspect confusion matrices and predicted class probabilities for every candidate model.
- [ ] Reconsider model selection criteria; do not select a model by ROC-AUC alone when its class predictions are unusable.
- [ ] Verify and repair date parsing; document ambiguous date formats and ordering.
- [ ] Reassess the canonical draft representation and test alternative set/count-based features.
- [ ] Test whether the two team identifiers provide a stable signal or cause memorization.
- [ ] Consider fold-safe historical team/hero statistics only if chronological ordering is reliable. Historical features must be computed using earlier matches only and without target leakage across folds.
- [ ] Re-run the complete notebook from a clean kernel and record the final metrics.

---

## 4. Goal G-02 — Hero clustering

### Objective

Discover groups of heroes with similar pick/ban usage characteristics. The purpose is descriptive analysis and pattern discovery, not predicting a winner.

### Planned workflow

1. Validate hero records and numeric features.
2. Select and scale numeric usage features.
3. Evaluate multiple K values using:
   - Elbow / inertia.
   - Silhouette score (higher is better).
   - Davies-Bouldin index (lower is better).
   - Calinski-Harabasz index (higher is better).
4. Compare cluster sizes and profiles.
5. Visualize clusters with PCA, heatmaps, and dendrograms.
6. Use Isolation Forest only to flag unusual observations; do not automatically delete outliers.
7. Export hero-to-cluster assignments and K evaluation metrics.

### Current observed result

- 89 active heroes.
- The current notebook selected **K=10** as its initial recommendation.
- K=5 had the highest Silhouette score in the previously audited run (approximately 0.3712).
- K=10 had the lowest Davies-Bouldin index in that run (approximately 0.8947).
- K=2 had the highest Calinski-Harabasz score in that run.
- The current K=10 profile includes clusters containing only 2 heroes, so the solution may be too fragmented for a useful explanation.

The earlier metric values above come from the prior audit; compare them with the latest execution before treating them as final.

### Expected result and acceptance criteria

- Select a K value that balances internal metrics, cluster size, and domain interpretability.
- Explain every cluster using its actual feature profile and member heroes.
- Identify very small clusters and explain whether they represent genuinely unusual usage patterns or an unstable partition.
- Treat PCA as a 2D projection, not proof that clusters are naturally separated in the original feature space.
- Export the final cluster assignments and evaluation table.

**Next hero clustering work**

- [ ] Compare K=4, K=5, and K=10 side by side.
- [ ] Review the Elbow curve, all three internal metrics, and silhouette plots.
- [ ] Inspect cluster sizes and member lists before choosing the final K.
- [ ] Write concise, evidence-based descriptions for each cluster.
- [ ] Verify exported CSV files match the final notebook run.

---

## 5. Goal G-03 — Team clustering

### Objective

Group teams with similar performance and play-style statistics. The clusters are descriptive profiles, not a definitive ranking.

### Planned workflow

1. Validate team identifiers and numeric statistics.
2. Convert average match duration into minutes.
3. Standardize numeric features before K-Means.
4. Evaluate K values with inertia, Silhouette, Davies-Bouldin, and Calinski-Harabasz.
5. Review cluster sizes and feature profiles.
6. Visualize using PCA, heatmaps, and dendrograms.
7. Flag unusual teams for inspection without automatically removing them.
8. Export team-to-cluster assignments and K evaluation metrics.

### Current observed result

The latest saved execution analyzed **22 teams** using five features.

| K | Silhouette | Davies-Bouldin | Calinski-Harabasz | Smallest cluster |
|---:|---:|---:|---:|---:|
| 2 | 0.2286 | 1.4140 | 9.2592 | 11 |
| 3 | 0.2656 | 1.1972 | 10.1415 | 5 |
| 4 | 0.2679 | 1.0781 | 9.6563 | 5 |
| 5 | 0.2626 | 0.9164 | 8.9149 | 1 |
| 6 | 0.2491 | 0.9715 | 8.3063 | 2 |

The current recommended solution is **K=4**, based on the average rank across the three internal metrics. Its cluster sizes are **5, 7, 5, and 5**.

The current cluster profiles suggest different statistical patterns, including a lower-win-rate/lower-KDA group and a higher-win-rate/higher-KDA group. Interpretations should be written from the displayed profile values, not from cluster number alone.

### Expected result and acceptance criteria

- Keep K=4 as the leading candidate unless another K has a stronger, more interpretable justification.
- Explain all four clusters using win rate, KDA, game duration, first-blood rate, and hero-pool size.
- Report cluster sizes and any unusual/small clusters.
- Do not describe cluster IDs as strength rankings.
- Acknowledge that 22 teams is a small number of entities; results are exploratory and may be sensitive to individual teams.

**Next team clustering work**

- [ ] Compare K=3, K=4, and K=5 in the final interpretation.
- [ ] Add or inspect per-cluster silhouette values.
- [ ] Review team membership and cluster profiles for domain plausibility.
- [ ] Explain why K=5's singleton cluster is or is not useful.
- [ ] Verify exported CSV files match the final notebook run.

---

## 6. Expected files and deliverables

| File | Role | Expected status |
|---|---|---|
| `Match.csv` | Match-level source data for classification | Source dataset |
| `Heroes.csv` | Hero-level source data for clustering | Source dataset |
| `Team.csv` | Team-level source data for clustering | Source dataset |
| `main.ipynb` | Full classification workflow and results | Main analysis notebook |
| `clustering.ipynb` | Hero and team clustering workflow | Main clustering notebook |
| `main.py` | Script counterpart / implementation for classification | Supporting code; keep consistent with notebook if maintained |
| `clustering.py` | Script counterpart / implementation for clustering | Supporting code; keep consistent with notebook if maintained |
| `DATASET_AUDIT.md` | Dataset quality, leakage, and baseline audit | Audit documentation |
| `ANALYSIS_PLAN.md` | Phased implementation and analysis history | Work plan |
| `PROJECT_GOALS.md` | Goals, dataset mapping, expected outcomes, and progress | This document |
| `hero_cluster_assignments.csv` | Hero cluster membership | Generated output |
| `team_cluster_assignments.csv` | Team cluster membership | Generated output |
| `hero_k_evaluation.csv` | Hero K evaluation metrics | Generated output |
| `team_k_evaluation.csv` | Team K evaluation metrics | Generated output |
| Cluster profile/visualization images | Visual evidence for cluster interpretation | Generated outputs; regenerate with final run |

Generated output files should be regenerated after the final notebook execution. Do not assume a previously committed CSV or image corresponds to the newest notebook code unless its generation time/run is verified.

---

## 7. Final project acceptance checklist

### Data and reproducibility
- [ ] All three source datasets load successfully.
- [ ] Data quality checks and target validation are documented.
- [ ] Random seeds, split strategy, and package requirements are recorded.
- [ ] Both notebooks run from a clean kernel without manual hidden state.
- [ ] Generated CSVs and charts correspond to the final notebook execution.

### Classification
- [ ] No post-match or target-derived feature leaks into predictors.
- [ ] All candidate models are compared with a Dummy baseline.
- [ ] Cross-validation and untouched holdout metrics are reported.
- [ ] Both classes have meaningful precision/recall.
- [ ] Date parsing is resolved before chronological validation is claimed.
- [ ] The 70% accuracy goal is reported honestly as achieved or not achieved.

### Clustering
- [ ] Hero K is justified using metrics, sizes, and interpretation.
- [ ] Team K is justified using metrics, sizes, and interpretation.
- [ ] Every cluster has a profile and member list.
- [ ] Outliers are investigated rather than automatically removed.
- [ ] PCA and dendrogram visualizations are described with their limitations.

### Reporting
- [ ] Explain the problem, dataset, methods, and results for each ML task.
- [ ] Explain why the final model/K was selected.
- [ ] Discuss limitations and possible improvements.
- [ ] Clearly distinguish current measured results from expected targets.

---

## 8. Current project status

| Workstream | Status | Main issue / next action |
|---|---|---|
| Dataset audit | Completed as an initial audit | Recheck date quality and keep audit synchronized |
| Classification implementation | Implemented and executed | Current selected KNN is worse than Dummy on holdout; improve evaluation/features |
| Classification target | Not achieved | 70% accuracy remains an experimental target |
| Hero clustering | Implemented and executed | Reconsider K=10 due to very small clusters |
| Team clustering | Implemented and executed | K=4 is a reasonable exploratory candidate |
| Documentation | In progress | Keep this file, audit, and analysis plan aligned |

## 9. Guiding principles

1. **No data leakage:** predictors must reflect information genuinely available at prediction time.
2. **No metric cherry-picking:** report multiple metrics and compare against a baseline.
3. **No fabricated targets:** never alter data or evaluation procedures merely to report 70% accuracy.
4. **Reproducibility:** record the split, seed, model configuration, and execution corresponding to each reported result.
5. **Interpretability:** cluster descriptions must be supported by feature profiles and member records.
6. **Honest limitations:** small datasets and small entity counts limit confidence in generalization.
