# SDSC8007 Mini Project Final Report

## Event Recommendation Engine Challenge

**Team:** Group30  Tangyijie 72540564  Qinchen 72540688  Wangyijun 72540318  
**Competition:** Kaggle Event Recommendation Engine Challenge  
**Task type:** Recommendation system / binary preference prediction with ranked output  
**Main metric:** MAP@200  

---

## 1. Task Description & Metric

Our project uses the Kaggle **Event Recommendation Engine Challenge** as the mini-project task. The competition asks participants to recommend events to users. In the raw data, each row is a candidate user-event pair, but the final goal is not just to classify one pair as positive or negative. For each user, the model should rank candidate events so that events the user is interested in are placed near the top.

We treated the task as a tabular recommendation problem. During training, the model predicts an interest score for each user-event pair. During evaluation or submission generation, candidate events are sorted by this score for each user.

The official competition metric is **MAP@200**. For each user, only the top 200 predicted events are considered. Average precision rewards a model when relevant events appear early in the ranked list. The final score is the mean of this average precision over users.

For one user, AP@200 can be written as:

```text
AP@200 = sum_k Precision@k * rel(k) / min(number of relevant events, 200)
```

where `rel(k)` is 1 if the event at rank `k` is actually relevant and 0 otherwise.

MAP@200 is more appropriate than plain accuracy for this task because recommendation quality depends heavily on the order of the list. ROC-AUC is still useful as a secondary diagnostic metric, but we used MAP@200 as the main model-selection score.

---

## 2. Data Analysis & Challenges

The dataset is built from several related tables rather than a single feature matrix. We used the following files:

| File | Rows | Role |
| --- | ---: | --- |
| `train.csv` | 15,398 | Labeled user-event interactions |
| `test.csv` | 10,237 | Candidate pairs without labels |
| `users.csv` | 38,209 | User metadata |
| `events.csv.gz` | 3,137,972 | Event metadata and topic-count features |
| `event_attendees.csv.gz` | 24,144 | Attendance response lists |
| `user_friends.csv.gz` | 38,202 | Friend lists |

The training set contains 2,034 unique users and 8,846 unique events. The test set contains 1,357 users and 6,173 events.

The label distribution is not balanced:

| Label type | Rows |
| --- | ---: |
| Interested (`interested = 1`) | 4,131 |
| Explicit not interested (`not_interested = 1`) | 514 |
| Neutral / weak negative | 10,753 |

![Training label distribution](outputs/eda_figures/eda_01_label_distribution.png)

This is one of the main data issues. Most non-positive rows are not explicit dislikes. They are better treated as neutral or weak negative examples. We used them for training because they still contain ranking information, but we did not interpret them as clean negative feedback.

The interaction distribution is also long-tailed. Some users and events appear many times, while most appear only a few times.

![Long-tail candidate structure](outputs/eda_figures/eda_02_long_tail_interactions.png)

This long-tail pattern also affects validation. If rows are split randomly, the same user can appear in both training and validation. This can inflate the score, especially for models with user-specific signals. For this reason, we used grouped cross-validation by user.

The invitation flag changes the observed interest rate, but invited rows account for only a small part of the training data.

![Invitation flag and interest rate](outputs/eda_figures/eda_03_invited_interest_rate.png)

Time information is also informative. Interaction volume changes over time, and the observed interest rate varies by hour.

![Temporal interaction patterns](outputs/eda_figures/eda_04_temporal_patterns.png)

User metadata provides additional context, but it is incomplete and not sufficient on its own.

![User metadata distribution](outputs/eda_figures/eda_05_user_profile.png)

The attendance tables describe event popularity and social context. The response lists are large, especially the invited list, and they can be summarized into event-level and friend-overlap features.

![Attendance response totals](outputs/eda_figures/eda_06_attendance_response_totals.png)

From the EDA, we identified the main modeling challenges:

- feature construction requires joining several tables;
- positive labels are sparse;
- neutral rows are noisy;
- many users and events have few observations;
- social influence matters but must be engineered from list-like fields;
- validation can be too optimistic if user leakage is not controlled.

These observations shaped both the feature design and the validation strategy.

---

## 3. Validation Strategy

The original Kaggle competition is no longer active, so the main evidence in this report comes from offline validation rather than a new official leaderboard submission. To keep the evaluation consistent, all main results use the same validation setting:

```text
5-fold GroupKFold by user
Primary metric: MAP@200
Secondary metric: ROC-AUC
Main seed: 42
```

Grouping by user means all candidate rows for the same user stay in the same fold. This makes the validation harder than a random row split, but it gives a more honest estimate of generalization. It also reduces the chance that the model benefits from seeing the same user during both training and validation.

The local MAP@200 implementation is in:

```text
src/eventrec/metrics.py
```

The training scripts use this evaluator when reporting cross-validation results. For experiments involving historical rates, the statistics were computed from the training split only before being applied to the validation split.

---

## 4. Baseline Model

We first established a tabular baseline. The pipeline joins interaction rows with user metadata, event metadata, attendance statistics, friend counts, and friend-overlap features. The baseline features include:

- invitation flag;
- user age and account age;
- event lead time, weekday, and hour;
- friend count;
- attendee totals and positive response ratio;
- yes/no attendee difference and ratio;
- event topic summary features;
- organizer match indicator;
- friend-overlap counts and rates;
- categorical metadata such as gender, locale, city, state, and country.

The baseline model is **Logistic Regression** with basic preprocessing. This model is easy to reproduce and provides a lower bound for later experiments.

Under 5-fold GroupKFold by user, the baseline achieved:

| Model | ROC-AUC | MAP@200 |
| --- | ---: | ---: |
| Logistic Regression | 0.6493 | 0.5951 |

This result shows that the joined features contain predictive signal, but the linear model is not flexible enough for the nonlinear relationships in the data.

---

## 5. Model Improvements

### 5.1 CatBoost and LightGBM

The largest improvement came from boosted tree models. This is consistent with the structure of our feature table, which mixes numeric features, categorical fields, social statistics, time features, and event metadata.

CatBoost was the best single model. It handles categorical variables well and can learn nonlinear feature interactions. In the current rerun, the default CatBoost model improved MAP@200 from 0.5951 to 0.7208.

CatBoost was then tuned with:

- depth = 8;
- learning rate = 0.03;
- L2 regularization = 3;
- iterations = 500.

The tuned model improved the score further:

| Model | ROC-AUC | MAP@200 |
| --- | ---: | ---: |
| CatBoost default | 0.7835 | 0.7208 |
| CatBoost tuned | 0.7858 | 0.7250 |

LightGBM was slightly weaker as a standalone model, but it provided a competitive second tree model:

| Model | ROC-AUC | MAP@200 |
| --- | ---: | ---: |
| LightGBM tuned | 0.7813 | 0.7207 |

### 5.2 Deep Learning Models

We also tested several deep learning models because this is a deep learning course project. The models included an embedding MLP, a Neural CF-style model, a two-tower reranker, and an FT-Transformer-style tabular model.

The simpler embedding models did not perform as well as the tree models. One reason is that the labeled training set is relatively small for deep recommendation models, especially under user-grouped validation. When validation users are separated from training users, the model cannot rely on memorizing user-specific behavior.

The best deep model was the **FT-Transformer**. It represents categorical features as tokens, transforms numeric features into token-like inputs, and uses a transformer encoder to learn feature interactions.

| Model | ROC-AUC | MAP@200 |
| --- | ---: | ---: |
| Embedding + MLP | 0.6681 | 0.6269 |
| Two-tower + reranker | 0.6662 | 0.6234 |
| Neural CF | 0.6761 | 0.6332 |
| FT-Transformer | 0.7485 | 0.6940 |

FT-Transformer outperformed the earlier neural baselines, but it did not surpass CatBoost or LightGBM. In this dataset, feature-engineered boosted trees performed better than the tested neural models.

### 5.3 Social and Attendance Features

The most task-specific feature engineering was based on friends and attendance. For each user-event pair, we compared the user's friend list with the event's response lists. We created features such as:

- number of friends who responded `yes`;
- number of friends who responded `maybe`;
- number of friends who were invited;
- number of friends who responded `no`;
- normalized overlap rates;
- whether any friend-overlap signal exists.

These features capture social connections between users and events. Event attendance statistics such as total response count, positive ratio, and yes/no contrast were also included.

### 5.4 Final Weighted Blend

After tuning CatBoost and LightGBM, we tested weighted blends of their out-of-fold predictions. In the current rerun, the best retained blend is:

```text
Final score = 0.50 * CatBoost score + 0.50 * LightGBM score
```

It achieved:

| Model | ROC-AUC | MAP@200 |
| --- | ---: | ---: |
| CatBoost tuned | 0.7858 | 0.7250 |
| LightGBM tuned | 0.7813 | 0.7207 |
| CatBoost + LightGBM weighted blend | 0.7884 | 0.7320 |

The gain is modest, suggesting that the two tree models capture partially different ranking patterns.

### 5.5 Attempts That Did Not Help

Some experiments did not improve validation performance:

- topic PCA did not improve CatBoost or FT-Transformer;
- raw topic columns were not consistently useful;
- user-context ranking features did not improve the final pipeline;
- fold-safe event/organizer historical rates were noisy;
- adding Neural CF to stacking or blending added little;
- GNN, word2vec, SVD, GCN, and two-tower BPR embeddings did not improve the tuned CatBoost baseline;
- manually added interaction cross-terms hurt CatBoost performance.

These results narrowed the final model selection to the boosted-tree pipeline.

---

## 6. Final Results

The final model reported in this project is:

```text
Tuned CatBoost + tuned LightGBM weighted blend
```

All scores below use 5-fold GroupKFold by user:

| Model | ROC-AUC | MAP@200 |
| --- | ---: | ---: |
| Logistic Regression baseline | 0.6493 | 0.5951 |
| Embedding + MLP | 0.6681 | 0.6269 |
| Two-tower + reranker | 0.6662 | 0.6234 |
| Neural CF | 0.6761 | 0.6332 |
| FT-Transformer | 0.7485 | 0.6940 |
| LightGBM tuned | 0.7813 | 0.7207 |
| CatBoost default | 0.7835 | 0.7208 |
| CatBoost tuned | 0.7858 | 0.7250 |
| CatBoost + LightGBM weighted blend | 0.7884 | 0.7320 |

![Model comparison under strict validation](outputs/ppt_figures/model_comparison_map200.png)

Compared with the Logistic Regression baseline, the final model improves MAP@200 from 0.5951 to 0.7320, an absolute gain of 0.1369.

We also compared the score with the saved public leaderboard file. The saved public leaderboard top score is 0.72876. Our 0.7320 result is slightly higher than that value, but the two numbers come from different evaluation settings because our main score is an offline grouped-CV result rather than a new official Kaggle submission.

Using the saved public leaderboard top score as a rough reference, the current rerun is consistent with the course requirement of reaching a Top-5-level result. This comparison is only approximate because the reported result is based on offline grouped cross-validation.

For this dataset and validation setup, CatBoost and LightGBM with engineered tabular features performed better than the tested deep models.

---

## 7. AI Tool Usage Statement

We used ChatGPT and Codex as support tools during the project. Their use was limited to code debugging, validation checks, note organization, and English editing.

The modeling decisions and experiments were based on our own project code and local runs. In particular, the feature pipeline, grouped validation protocol, model comparisons, and final result interpretation were checked against local artifacts such as `outputs/final_comparison.txt` and the out-of-fold prediction files.

We did not use AI to copy a complete submission-ready solution.

---

## 8. Discussion & Reflection

Validation design had a large effect on the measured results. In this recommendation task, a random row split can be optimistic because the same user may appear in both training and validation. Grouping by user produced a stricter evaluation setting.

Tabular boosted-tree models outperformed the tested neural models. Given the size and structure of the labeled interaction table, CatBoost and LightGBM made better use of the engineered features.

Social and attendance features played an important role in the final pipeline. Friend-overlap statistics and event response summaries contributed more than several generic feature additions.

There are still limitations:

- neutral labels are ambiguous;
- sparse users and sparse events remain difficult;
- the final model uses pointwise scores rather than directly optimizing MAP@200;
- the final score is offline CV, not a new official leaderboard submission;
- graph-based models may need more careful design than the versions tested here.

## 9. Reproducibility

The main code is organized under `src/` and `scripts/`.

The verified runtime environment for the final rerun was Windows with Python 3.12.

Public code repository:

`https://github.com/Moshenluo/SDSC8007-EventRec-Group30`

| Path | Purpose |
| --- | --- |
| `src/eventrec/data.py` | Data loading and table preparation |
| `src/eventrec/features.py` | Feature construction |
| `src/eventrec/metrics.py` | MAP@200 metric implementation |
| `src/eventrec/history.py` | Fold-safe historical features |
| `src/eventrec/models/tabular/baseline/modeling.py` | Tabular model factory |
| `src/eventrec/models/deep/*` | Deep model implementations |
| `scripts/models/tabular/baseline/train.py` | Baseline and CatBoost training |
| `scripts/submission/make_submission_blend.py` | Final submission-style prediction generation |
| `scripts/models/deep/embedding_mlp/train.py` | Embedding MLP experiment |
| `scripts/models/deep/neural_cf/train.py` | Neural CF experiment |
| `scripts/models/deep/two_tower_rerank/train.py` | Two-tower reranker experiment |
| `scripts/models/deep/tab_transformer/train.py` | FT-Transformer experiment |
| `scripts/models/ensemble/weighted_blend/final_blend_tuned.py` | Final CatBoost + LightGBM blend |

Main output files:

| Path | Purpose |
| --- | --- |
| `outputs/final_comparison.txt` | Main experiment summary |
| `outputs/oof_blend_tuned_v2.csv` | Final blend out-of-fold predictions |
| `outputs/submission_best.csv` | Submission-style prediction file |
| `outputs/eda_figures/*.png` | EDA figures used in this report |
| `outputs/ppt_figures/model_comparison_map200.png` | Model comparison figure |

Install dependencies with:

```bash
pip install -r requirements.txt
```

Run the final blend:

```bash
python scripts/models/ensemble/weighted_blend/final_blend_tuned.py
```

Build the final submission file:

```bash
python scripts/submission/make_submission_blend.py
```

Run the baseline:

```bash
python scripts/models/tabular/baseline/train.py --folds 5 --model logreg
```

Run tuned CatBoost:

```bash
python scripts/models/tabular/baseline/train.py --folds 5 --model catboost --iterations 500 --depth 8 --learning-rate 0.03 --l2-leaf-reg 3
```

The main scripts use seed 42 where applicable. CatBoost sets `random_seed = 42`; NumPy and PyTorch seeds are also set in the deep learning scripts. Some GPU-based neural runs may vary slightly, but the final reported result is based on fixed grouped splits and saved out-of-fold predictions.

---

## Conclusion

This project reproduced an event recommendation task and built a complete modeling pipeline around it: EDA, feature engineering, leakage-aware validation, baseline modeling, deep learning experiments, boosted-tree tuning, ensembling, and reproducibility documentation.

The final model is a tuned CatBoost + LightGBM weighted blend. Under 5-fold GroupKFold by user, it reached MAP@200 = 0.7320. Among the tested approaches, the best result came from boosted trees with social, attendance, time, and event features.

---

## Contribution Statement

The contribution distribution in this group is as follows:

- Tangyijie: 60%
- Qinchen: 20%
- Wangyijun: 20%
