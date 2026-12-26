# Used Car Price Prediction

End-to-end supervised machine learning regression experiment predicting used car sale prices (`price_usd`) from 10,000 listings across 12 features using the Kaggle [Used Car Price Prediction](https://www.kaggle.com/datasets/therohithanand/used-car-price-prediction) dataset.

> Note: Narrative cells and plot labels inside the notebook are in Hungarian; all code, pipelines, and metrics follow standard scikit-learn conventions.

## Highlights

- **Exploratory Data Analysis (EDA):** Identified that `service_history="None"` is a valid category rather than a missing value (`keep_default_na=False`), spotted lower-bound price censoring at `$1,000` (51 cars), and noted synthetic anomalies in the dataset (e.g. diesel Teslas and engine displacement on electric vehicles).
- **Leakage-free preprocessing:** 80/20 train-test split performed before fitting a `ColumnTransformer` (`StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`) inside scikit-learn `Pipeline` objects, replacing `make_year` with `car_age`.
- **Model selection via 5-fold cross-validation:** Compared a mean baseline (`DummyRegressor`), full and reduced-feature `LinearRegression`, depth-tuned `DecisionTreeRegressor`, and `RandomForestRegressor` exclusively on the training set before touching the test set.
- **Error & coefficient analysis:** Residual plots, low-price censoring bias check (`<= $1,100`), and standardised feature coefficients.

## Test Set Results

| Model | MAE (USD) | RMSE (USD) | R² |
| --- | ---: | ---: | ---: |
| Dummy (mean baseline) | 2,266 | 2,822 | -0.001 |
| **Linear Regression** | **791** | **991** | **0.877** |
| **Linear Regression (reduced features)** | **791** | **991** | **0.877** |
| Random Forest (`n_estimators=200`, `min_samples_leaf=3`) | 850 | 1,067 | 0.857 |
| Decision Tree (`max_depth=8`) | 988 | 1,254 | 0.802 |

Linear regression outperformed tree-based models (~65% lower MAE than the baseline), showing that the underlying data-generating process is largely linear with random noise and that engine size, electric fuel type, car age, and owner count drive nearly all of the explained variance.

## Files

- `used_car_price_prediction.ipynb` — Complete notebook with code, rendered plots, and Hungarian analysis
- `requirements.txt` — Python dependencies

## Running Locally

```bash
pip install -r requirements.txt
jupyter notebook used_car_price_prediction.ipynb
```
