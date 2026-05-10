# Final Deliverables Checklist

## Course Requirements

| Requirement | Status | Evidence |
| --- | --- | --- |
| Select one Kaggle task | Done | Event Recommendation Engine Challenge |
| Task description and metric | Done | `FINAL_REPORT.md`, Section 1 |
| Data analysis and challenges | Done | `FINAL_REPORT.md`, Section 2; `outputs/eda_figures/` |
| Validation strategy | Done | `FINAL_REPORT.md`, Section 3 |
| Leakage prevention | Done | 5-fold GroupKFold by user |
| Baseline model | Done | Logistic Regression, MAP@200 = 0.5951 |
| Model improvements | Done | CatBoost, LightGBM, FT-Transformer, blend |
| Hyperparameter tuning | Done | Tuned CatBoost and tuned LightGBM settings documented |
| Final results | Done | Best retained model MAP@200 = 0.7320 |
| AI usage statement | Done | `FINAL_REPORT.md`, Section 7 |
| Discussion and reflection | Done | `FINAL_REPORT.md`, Section 8 |
| Reproducibility | Done | `FINAL_REPORT.md`, Section 9 |
| Final presentation | Done | `output/8007.pptx` |

## Main Files

| File / Folder | Purpose |
| --- | --- |
| `FINAL_REPORT.md` | Final report source (Markdown) |
| `output/doc/` | Word report files (e.g. `SDSC8007_EventRec_Final_Report.docx`) |
| `output/8007.pptx` | Final presentation |
| `outputs/final_comparison.txt` | Main experiment comparison |
| `outputs/oof_blend_tuned_v2.csv` | Final blend OOF predictions |
| `outputs/submission_best.csv` | Submission-style prediction output |
| `outputs/eda_figures/` | EDA figures for report |
| `outputs/ppt_figures/` | Figures used in the presentation |
| `src/eventrec/` | Reusable project package |
| `scripts/models/` | Reproducible experiment scripts |
| `requirements.txt` | Python dependencies (install before running scripts) |
| `archive/` | Non-essential files zipped for reference (`SDSC8007_nonessential_*.zip`) |

## Final Model

```text
Tuned CatBoost + tuned LightGBM weighted blend
Validation: 5-fold GroupKFold by user
Primary metric: MAP@200
Final MAP@200: 0.7320
Final ROC-AUC: 0.7884
```

## Cleaned Items

Removed from the workspace because they were temporary or generated artifacts:

- `temp_user_repo/`
- `temp_node_repo/`
- `catboost_info/`
- all `__pycache__/` directories

Large non-trunk copies (backups, duplicate code snapshots, draft slide text, extra PPTX/DOCX variants, Kaggle zip bundle, etc.) are preserved under `archive/SDSC8007_nonessential_*.zip` — see `archive/_ARCHIVE_README.txt`.

The following were intentionally kept:

- `data/`
- `src/`
- `scripts/`
- `outputs/`
- `output/doc/`
- final presentation under `output/8007.pptx`
- teacher instruction PDF
- experiment notes and final comparison files
