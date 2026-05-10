# Event Recommendation Engine Challenge

Starter project for the SDSC8007 mini project based on Kaggle's `Event Recommendation Engine Challenge`.

## Project Layout

- `data/`: competition data files
- `scripts/models/tabular/baseline/`: traditional tabular baseline scripts
- `scripts/models/deep/embedding_mlp/`: deep learning model scripts
- `scripts/models/deep/neural_cf/`: neural collaborative filtering style deep model scripts
- `scripts/models/deep/two_tower_rerank/`: two-tower retrieval plus re-ranking experiment
- `scripts/models/deep/tab_transformer/`: FT-Transformer style tabular deep learning track
- `scripts/models/ensemble/weighted_blend/`: final CatBoost + LightGBM blending experiment
- `src/eventrec/`: reusable project code
- `src/eventrec/models/`: model-specific implementations grouped by family and model name

## Baseline Scope

The current baseline:

- loads only the rows and events needed for `train.csv`
- builds lightweight user, event, social, attendance, and friend-overlap features
- can optionally add fold-safe user/event/organizer history features
- creates a binary label from `interested`
- uses grouped cross-validation by user
- reports both ROC-AUC and local `MAP@200`

`MAP@200` is the more competition-aligned metric and should be the primary score for your report.

## Environment

```bash
pip install -r requirements.txt
```

## Run

```bash
python scripts/models/tabular/baseline/train.py
python scripts/models/deep/embedding_mlp/train.py
python scripts/models/deep/neural_cf/train.py
python scripts/models/deep/two_tower_rerank/train.py
python scripts/models/deep/tab_transformer/train.py
python scripts/models/ensemble/weighted_blend/final_blend_tuned.py
```

Optional arguments:

```bash
python scripts/models/tabular/baseline/train.py --folds 5 --model catboost
python scripts/models/tabular/baseline/train.py --folds 5 --model catboost --iterations 500 --depth 8 --learning-rate 0.03 --l2-leaf-reg 3
python scripts/models/tabular/baseline/train.py --folds 5 --model catboost --use-history
python scripts/models/tabular/baseline/train.py --folds 5 --model catboost --use-topic-pca
```

The report-facing model set focuses on the logistic baseline, CatBoost, LightGBM,
FT-Transformer, and the final CatBoost + LightGBM weighted blend. Exploratory
switches such as history features, topic PCA, raw topic columns, and user-context
features are kept in code for reproducibility, but they are not part of the
final retained run.

Build the final submission-style prediction file:

```bash
python scripts/submission/make_submission_blend.py
```

Default output:

- `outputs/submission_best.csv`
- `outputs/oof_blend_tuned_v2.csv`
- `outputs/final_comparison.txt`

Supported models:

- `logreg`
- `rf`
- `catboost`

## Notes

- The final reported model is a tuned CatBoost + tuned LightGBM weighted blend with `0.50 / 0.50` weights.
- Features are intentionally interpretable so the modeling choices can be explained in the report and presentation.
- The event table is very large, so the pipeline only reads the event rows referenced by the interaction data.
- New method folders can be added incrementally without disturbing the retained report-facing baseline models.
