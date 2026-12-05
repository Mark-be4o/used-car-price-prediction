# Used Car Price Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-regression-F7931E?logo=scikit-learn&logoColor=white)
![Notebooks](https://img.shields.io/badge/Jupyter-2_notebooks-F37626?logo=jupyter&logoColor=white)

Predicting used car listing prices from a small public dataset: data cleaning, feature engineering from text fields, EDA, and a comparison of linear, polynomial, Ridge and Lasso regression on a log-transformed price.

## Highlights

- **Cleaning:** price (`$15,000`) and mileage (`51,000 mi.`) are stored as text and converted to numbers; `clean_title` (596 missing, a single unique value) is dropped; 170 `fuel_type` and 113 `accident` values are missing and handled at encoding time.
- **Outliers:** an IQR rule removes 244 listings (6.1%) priced above the upper bound, leaving 3,765 rows with prices up to about $99K.
- **Feature engineering:** car age, horsepower and engine size parsed from the free-text `engine` field, mileage per year, automatic-transmission flag, accident flag.
- **EDA:** `horsepower` has the strongest positive correlation with price (0.66) and mileage the strongest negative (-0.64).
- **Best model:** degree-2 polynomial regression and Ridge reach test R² of about **0.714** (MAE about $7,583), versus 0.620 for plain linear regression.

## Dataset

[Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset) (Kaggle): 4,009 listings, 12 columns (brand, model, model year, mileage, fuel type, engine, transmission, colours, accident history, clean title, price). The data is **not included in this repo**.

## Approach

1. Clean types, drop `clean_title`, remove price outliers with the IQR rule.
2. Engineer features; keep the 20 most frequent models and group the rest as `Other`.
3. Take the log of price as the target; 80/20 train/test split (`random_state=42`).
4. Target-encode `brand`, `model`, `ext_col` and `int_col` with the training-set median log price.
5. Pipeline: median imputer, standard scaler, polynomial features, regressor. Predictions are back-transformed to dollars for evaluation.

## Results

From the saved outputs of `car_price_prediction.ipynb` (20% hold-out test set, metrics in dollars after back-transforming):

| Model | Test MAE | Test RMSE | Test R² | Train R² |
|---|---|---|---|---|
| Linear | 8,341.87 | 12,904.56 | 0.620 | 0.713 |
| Polynomial (degree 2) | 7,582.82 | 11,202.62 | **0.714** | 0.789 |
| Ridge (degree 2, alpha=1) | 7,583.05 | 11,204.07 | 0.714 | 0.789 |
| Lasso (degree 2, alpha=1) | 16,769.28 | 22,058.12 | -0.110 | -0.107 |

- Ridge matches the polynomial model; alpha was not tuned.
- Lasso with alpha=1 has a negative R², worse than predicting the mean. This is consistent with the penalty being too strong here, but no other alpha was tried, so it is not confirmed.
- `car_price_prediction_v2.ipynb` is a variant of the same pipeline that loads a local `used_cars.csv`. Its saved copy has outputs only up to the data-cleaning and EDA steps; its model cells were not executed, so the results above come from the first notebook only.

## Limitations

- Test scores apply to listings under about $99K, since outliers were removed before the split.
- Target encoding uses training-set medians that include each training row's own price, so train scores are somewhat optimistic.
- The "top 20 models" grouping is computed on the full dataset before the split.
- Missing `accident` is encoded as "accident reported" and missing or unmapped `fuel_type` as gasoline; these are simplifying choices.
- Single random split, no cross-validation, and no hyperparameter tuning.
- `car_age` uses a hard-coded current year (2026).

## Project structure

```
used-car-price-prediction/
├── car_price_prediction.ipynb
├── car_price_prediction_v2.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/used-car-price-prediction.git
cd used-car-price-prediction
pip install -r requirements.txt
jupyter notebook
```

**Data.** `car_price_prediction.ipynb` downloads the dataset with `kagglehub`, which needs a free Kaggle account and API credentials. `car_price_prediction_v2.ipynb` expects `used_cars.csv` (from the Kaggle link above) in the working directory.

## Next steps

- Tune Ridge and Lasso (`RidgeCV`, `LassoCV`) over a wider alpha range, and use cross-validation.
- Do target encoding with out-of-fold statistics inside a `Pipeline`, and fit the model grouping on the training split only.
- Try tree ensembles (random forest, gradient boosting) and compare with and without outlier removal.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
