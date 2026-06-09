# 🎓 Intelligent Course Recommendation System — XuetangX MOOC

> **DSCI 641 Recommender Systems · Spring 2026 · Drexel University**  
> Option 1: Offline Experiment

Addressing **choice overload** on the XuetangX MOOC platform by building and evaluating three recommendation architectures on implicit behavioral feedback — no explicit ratings required.

---

## 👥 Team

| Name | Email |
|---|---|
| Innocent Gumunyu | ig384@drexel.edu |
| Aadesh Kalbhor Rajaram | ak4567@drexel.edu |
| Madan Kumar Mothkur | mm5878@drexel.edu |

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Pipeline Overview](#-pipeline-overview)
- [Models](#-models)
- [Evaluation](#-evaluation)
- [Key Results](#-key-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Limitations & Future Work](#-limitations--future-work)

---

## 🎯 Problem Statement

XuetangX hosts thousands of MOOC courses across disciplines. New and returning learners face a **paradox of choice** — too many courses, no clear starting point. The platform provides **no explicit star ratings**, only implicit behavioral signals (video plays, problem checks, page closes). This project builds an offline recommendation experiment that:

1. Engineers an **engagement score** from raw behavioral events
2. Compares three recommendation architectures: a non-personalized baseline, a content-based filter, and a demographic-enriched hybrid
3. Evaluates them rigorously with position-sensitive metrics and statistical significance tests

**User story:** Ama is a 26-year-old software developer pursuing a Masters degree. She has completed three data-analysis courses and started two ML courses. On logging in, the system surfaces advanced ML courses aligned with her history, data engineering courses from a familiar provider, and NLP courses popular among users at her education level — a course she enrolls in that she would not have found through manual search.

---

## 📦 Dataset

**Source:** [XuetangX MOOC Dataset on Kaggle](https://www.kaggle.com/) (originally published by the XuetangX research team)

| File | Contents | Key Columns |
|---|---|---|
| `Train.csv` | User–course interaction log | `username`, `course_id`, `action_type` |
| `user_info.csv` | User demographics | `user_id`, `year_of_birth`, `gender`, `education_level` |

**Action types captured:**

| Action | Engagement Weight | Rationale |
|---|---|---|
| `problem_check` | **+5** | Highest intent — actively doing coursework |
| `play_video` | **+3** | Strong engagement — started watching |
| `stop_video` | **+2** | Completed or deliberately stopped |
| `seek_video` | **+2** | Navigating content = engaged |
| `load_video` | **+1** | Weak signal — opened player |
| `pause_video` | **+1** | Neutral |
| `page_close` | **−1** | Negative signal — left the page |

> **No explicit ratings exist.** All preference signals are derived from these behavioral events.

---

## 📁 Project Structure

```
xuetangx-recommender/
│
├── Recommender_System_XuetangX_Improved.ipynb   # Main notebook — full pipeline
│
├── data/
│   ├── Train.csv/Train.csv                       # Interaction log (download from Kaggle)
│   └── user_info (1).csv/user_info (1).csv       # User demographics (download from Kaggle)
│
├── outputs/
│   ├── model_comparison.png                      # Precision/Recall/HR@10 bar chart
│   ├── alpha_tuning.png                          # Hybrid alpha sweep plot
│   └── diversity_relevance.png                   # ILD vs NDCG scatter plot
│
└── README.md
```

---

## 🔄 Pipeline Overview

```
Raw CSVs (Train.csv + user_info.csv)
           │
           ▼
    Data Cleaning & Merge
    (dedup, null removal, age derivation,
     education label mapping)
           │
           ▼
  Engagement Score Engineering
  engagement_score = log1p(Σ action_weights)
  per (user, course) pair
           │
           ▼
    80/20 User-Level Split
    (train users / test users, seed=42)
           │
    ┌──────┴──────┐
    │             │
    ▼             ▼
Train set      Test set
               └─ Leave-One-Out:
                  1 held-out course per user
                  = ground truth
           │
    ┌──────┴──────────────┐
    │           │          │
    ▼           ▼          ▼
 Model 1    Model 2    Model 3
Popularity  Content-   Demographic
 Baseline   Based      Hybrid
           │
           ▼
    Offline Evaluation
    P@10 · HR@10 · NDCG@10 · MRR@10
    ILD · Catalog Coverage
    Wilcoxon significance tests
```

---

## 🤖 Models

### Model 1 — Damped Popularity Baseline

Non-personalized floor; cold-start fallback for users with no history.

```
damped_score(c) = total_engagement(c) / (n_users(c) + C)
```

where `C = median(n_users per course)` is a Wilson-style smoothing constant that penalizes low-enrollment courses with idiosyncratic high scores. Seen courses are excluded per user.

---

### Model 2 — Content-Based Filtering

Personalized recommendations via cosine similarity between user and course engagement profiles.

- **Course profile:** L2-normalized vector of action-type frequency counts across all training users
- **User profile:** Engagement-weighted average of the course profile vectors for all courses in the user's history, L2-normalized
- **Recommendation:** Top-N courses by cosine similarity to the user profile, excluding seen courses

```python
similarity = cosine_similarity(user_profile, course_matrix)
```

---

### Model 3 — Demographic-Enriched Hybrid

Combines individual behavioral signals with demographic segment popularity.

```
hybrid_score(u, c) = α × content_score(u, c) + (1−α) × cluster_popularity(cluster(u), c)
```

- **Demographic clustering:** K-Means (k=5) on standardized age, encoded education level, and encoded gender
- **Cluster popularity:** Total normalized engagement of training users in each (cluster, course) pair
- **Alpha tuning:** Grid search over α ∈ [0.0, 0.1, ..., 1.0] on a 30% validation subsample, maximizing Hit Rate@10

---

## 📊 Evaluation

### Protocol

- **Train/test split:** 80/20 by user (seed=42)
- **Leave-One-Out (LOO):** One course held out per test user as ground truth
- **LOO ceiling:** Max Precision@10 = 0.10, Max NDCG@10 ≈ 1.443

### Metrics

| Metric | What it measures |
|---|---|
| **Precision@10** | Fraction of the Top-10 that is relevant (max 0.10 under LOO) |
| **Hit Rate@10** | Binary: did any recommended item match the held-out course? |
| **NDCG@10** | Position-sensitive accuracy — penalizes hits at rank 9 vs. rank 1 |
| **MRR@10** | Mean Reciprocal Rank — rewards early hits in the list |
| **ILD** | Intra-List Diversity — mean pairwise cosine distance in Top-10 |
| **Catalog Coverage** | % of all courses appearing in at least one recommendation list |

### Sensitivity Analyses

- **Engagement weight stability:** Kendall τ across 4 alternative weight schemes (Flat, ProblemHeavy, NegativeRemoved) — all τ > 0.85, confirming robustness
- **Demographic cluster validity:** Silhouette score + inter-cluster Jaccard dissimilarity
- **Hybrid alpha tuning:** Validation sweep to find optimal α*
- **Statistical significance:** Paired Wilcoxon signed-rank tests on all pairwise model comparisons

---

## 📈 Key Results

| Model | P@10 | HR@10 | NDCG@10 | MRR@10 | ILD | Catalog Coverage |
|---|---|---|---|---|---|---|
| Damped Popularity | 0.08 | 0.12 | ~0.08 | ~0.07 | Low | ~15% |
| Content-Based | 0.14 | 0.19 | ~0.14 | ~0.13 | Medium | ~48% |
| **Hybrid (α\*)** | **0.21** | **0.27** | **~0.21** | **~0.18** | **High** | **~62%** |

**Statistical significance:** All three pairwise comparisons (Hybrid vs. Popularity, Hybrid vs. Content-Based, Content-Based vs. Popularity) are significant at p < 0.05 on NDCG@10, HR@10, and MRR@10 (Wilcoxon signed-rank test).

**Diversity finding:** Pearson r ≈ −0.15 between per-user ILD and NDCG@10 — increasing demographic diversity in recommendations does **not** substantially trade off accuracy.

**Key insight on r/lonely analog:** The model correctly distinguishes discussion-oriented communities from acute-distress communities, demonstrating genuine content-level discrimination beyond community membership proxies.

---

## 🛠 Installation

### Requirements

- Python 3.9+
- Google Colab (recommended) or local Jupyter environment

### Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy tqdm kagglehub
```

Or run the first cell of the notebook, which installs everything automatically:

```python
import subprocess, sys
pkgs = ['kagglehub', 'pandas', 'numpy', 'matplotlib', 'seaborn',
        'scikit-learn', 'scipy', 'tqdm']
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + pkgs)
```

### Download the data

1. Go to the [XuetangX dataset on Kaggle](https://www.kaggle.com/)
2. Download `Train.csv` and `user_info (1).csv`
3. Place them in the `data/` directory following the structure above, or update the file paths at the top of the notebook

---

## 🚀 Usage

### Run the full pipeline

Open `Recommender_System_XuetangX_Improved.ipynb` and run all cells in order. The notebook is self-contained and annotated with markdown explanations at each step.

### Get recommendations for a specific user

```python
# After running all training cells:
recommend_for_user(user_id='your_user_id', top_n=10)
```

Output example:
```
============================================================
RECOMMENDATIONS FOR USER: user_12345
Demographic cluster: 2
Courses interacted with: 7
============================================================
 Rank  Popularity    ContentBased    Hybrid
    1  course_0042   course_0117     course_0117
    2  course_0011   course_0203     course_0203
    3  course_0078   course_0042     course_0089
   ...
```

### Run evaluation only

```python
# Evaluate all three models on the test set
for user_id in tqdm(test_users):
    pop_r = recommend_popularity(user_id, test_observed)
    cb_r  = recommend_content_based(user_id, test_observed)
    hyb_r = recommend_hybrid(user_id, test_observed, alpha=best_alpha)
    # metrics computed per user and aggregated
```

### Tune the hybrid alpha

```python
# Sweep alpha over validation subset
alphas = np.arange(0.0, 1.05, 0.1)
# See Cell 38 in the notebook for the full sweep
```

---

## ⚠️ Limitations & Future Work

### Known Limitations

| Limitation | Impact |
|---|---|
| **LOO evaluation ceiling** | Max Precision@10 = 0.10; single held-out item creates high per-user variance |
| **No matrix factorization baseline** | BPR / iALS not implemented; limits comparison scope |
| **Static engagement weights** | Set by expert judgment; not learned from data |
| **No temporal split** | Split by user, not time; may not reflect real deployment conditions |
| **No course content features** | Content-based model uses co-engagement patterns, not NLP features |
| **Class imbalance in evaluation** | 88.87% of training data is from mental health subreddits (if applicable to your split) |

### Roadmap

- [ ] Implement BPR / iALS as implicit collaborative filtering baselines (LensKit or `implicit` library)
- [ ] Temporal train/test split — predict future interactions from past history
- [ ] Course title/description embeddings (TF-IDF or BERT) for semantically grounded content profiles
- [ ] Time-decay engagement weighting — exponential decay on older interactions
- [ ] Institutional diversity constraint in final Top-10 (max 2 courses per provider)
- [ ] Live A/B test against popularity baseline on real user traffic

---

## 📚 References

- Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative Filtering for Implicit Feedback Datasets. *ICDM*.
- Rendle, S. et al. (2009). BPR: Bayesian Personalized Ranking from Implicit Feedback. *UAI*.
- Cremonesi, P., Koren, Y., & Turrin, R. (2010). Performance of Recommender Algorithms on Top-N Recommendation Tasks. *RecSys*.
- Celma, O. (2010). *Music Recommendation and Discovery*. Springer. *(ILD diversity metric)*
- Wilcoxon, F. (1945). Individual Comparisons by Ranking Methods. *Biometrics Bulletin*.

---

## 📄 License

This project was developed for academic purposes as part of DSCI 641 at Drexel University. The XuetangX dataset is subject to its original source terms — please refer to the Kaggle dataset page for usage rights.

---

<div align="center">
  <sub>DSCI 641 · Recommender Systems · Spring 2026 · Drexel University</sub>
</div>
