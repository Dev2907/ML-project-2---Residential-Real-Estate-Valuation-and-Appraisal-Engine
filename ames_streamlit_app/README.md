# Ames Home Price Estimator

A small Streamlit interface for the Ames Housing project. It loads the saved, selected CatBoost pipeline and accepts the 68 raw property features expected by that pipeline. Preprocessing stays inside the saved model pipeline.

## Run locally

From this folder, create an environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\Scripts\activate` instead. Open the local URL printed by Streamlit.

## Model choice

The app uses `ames_best_model_pipeline.joblib`, the CatBoost pipeline selected by five-fold training cross-validation. CatBoost had the lowest held-out validation MAE in the project comparison ($12,681; RMSE $20,177; R² 0.949). Tuned XGBoost had a slightly lower validation RMSE ($19,400) and higher R² (0.953), while CatBoost had the lower MAE.

## Input handling

- The form is generated from `feature_schema.json` and follows the saved model's 68-feature input schema.
- Field labels use plain-language names, and the small help icon beside each input shows the definition, units, and category/rating guide on hover.
- Categorical choices come from the Ames data, with explicit options for structural absences such as no alley, basement, or garage.
- Numeric defaults and ranges are based on the source dataset. Optional missing measurements are passed as missing so the fitted pipeline can impute them.
- The “Value unknown” checkboxes update immediately and disable their paired numeric input.
- The form excludes record identifiers, sale dates, sale type, sale condition, and sale price.

## Scope

The model represents historical Ames, Iowa transactions from 2006–2010. The displayed estimate is in the dataset's historical dollars. It should not be interpreted as a current market price, appraisal, or guarantee. The app is a project demonstration, not a deployed valuation service.

## Files

- `app.py`: Streamlit interface
- `ames_best_model_pipeline.joblib`: selected fitted pipeline
- `feature_schema.json`: feature defaults, ranges, categories, and form groups
- `requirements.txt`: runtime dependencies
