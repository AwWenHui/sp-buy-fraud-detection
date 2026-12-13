# Team Files

These files were written by my teammates, or jointly by the team, for the ST1519 Agile MLOps group project (SP-buy fraud detection). They are included so the full pipeline can be understood. They are **not** part of my individual contributions, which are listed in the main README.

| File | What it does | Written by |
| --- | --- | --- |
| `feature_engineering.ipynb` | Creates the features used for model training | Teammate |
| `fraud_models_comparison.ipynb` | Compares the models trained by the team | Teammates |
| `model_verification.ipynb` | Checks the registered models and MLflow runs | Teammate |
| `etl_pipeline.py` | Cleans new data, loads it into RDS and triggers model retraining | Teammate |

The automated model retraining script (`src/models/model_retraining.py`) was built jointly. See the main README for the parts I worked on.

## Notes

- These files are shared with my teammates' permission.
- They are included to show the full pipeline. They are not set up to run on their own from this repository, because the original project folder layout and datasets are not included.
- Outputs have been cleared and credentials removed.