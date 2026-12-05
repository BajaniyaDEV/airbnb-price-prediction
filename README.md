# StayWise: Airbnb Price Prediction (NYC)

Predicting the nightly price of Airbnb listings in New York City with machine learning. The raw data is stored in **Amazon S3**, every model is tracked with **MLflow**, and the best model is registered in the **MLflow Model Registry**.

**Best model:** Tuned Random Forest, with R² 0.643 on log price and an average error (MAE) of **$42.44 per night**. It is registered as `staywise-price-model` version 1 with the alias `champion`.

---

## 1. Project Overview

StayWise wants to help hosts set a fair nightly price for their listings. This project builds a regression model that estimates a listing's price from its location, room type, availability and review activity.

### Objectives

- Store the raw dataset in an **Amazon S3** bucket and load it from there.
- Explore and clean the data (missing values, invalid prices, extreme outliers).
- Engineer useful features, such as **distance to Times Square**.
- Train and compare four regression models.
- Track parameters, metrics, plots and models with **MLflow Experiment Tracking**.
- Register the best model in the **MLflow Model Registry** with the alias `champion`.

---

## 2. Dataset

| Item | Details |
|------|---------|
| Source | New York City Airbnb Open Data (Dgomonov, 2019) on Kaggle, based on Inside Airbnb data |
| Size | 48,895 listings × 16 columns |
| Target | `price` (USD per night), modelled as `log_price = log(1 + price)` |
| S3 location | `s3://staywise-airbnb-dev-2026/airbnb/raw_data/listings.csv` |
| AWS region | `us-east-2` |

Main columns: `neighbourhood_group` (borough), `neighbourhood`, `latitude`, `longitude`, `room_type`, `price`, `minimum_nights`, `number_of_reviews`, `last_review`, `reviews_per_month`, `calculated_host_listings_count`, `availability_365`.

> **The dataset is not committed to this repository.** `data/` and `*.csv` are listed in `.gitignore`. The notebook uploads the local copy (`data/listings.csv`) to S3 and then reads it back from S3 (see [Setup and How to Run](#3-setup-and-how-to-run)).

---

## 3. Setup and How to Run

### Prerequisites

- Python 3.12 (tested with Python 3.12.2, MLflow 3.18.0 and scikit-learn 1.9.1)
- AWS CLI v2, a recent version that includes the `aws login` command (check with `aws login help`)
- An AWS account that can read and write the S3 bucket
- A macOS or Linux terminal

### Step 1: Create and activate a virtual environment

```bash
cd airbnb-price-prediction
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install the dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Sign in to AWS with `aws login`

```bash
aws login
```

This opens your browser so you can sign in with your AWS Management Console account. If the CLI asks for a region, enter `us-east-2`. The AWS CLI then saves a login session in the `default` profile of `~/.aws/config` and gets temporary credentials, which it refreshes automatically while the session is valid. When the session expires, run `aws login` again.

### Step 4: Add the `notebook` profile to `~/.aws/config`

The notebook connects to S3 with `boto3.Session(profile_name='notebook')`. The `notebook` profile does not contain any keys. Instead, it uses `credential_process` to ask the AWS CLI for the temporary credentials from your `aws login` session.

1. Find the full path of the AWS CLI:

   ```bash
   which aws
   ```

2. Open the AWS config file in a text editor:

   ```bash
   nano ~/.aws/config
   ```

3. Add these lines at the end of the file. If the path from step 1 is different, replace `/usr/local/bin/aws` with it:

   ```ini
   [profile notebook]
   region = us-east-2
   credential_process = /usr/local/bin/aws configure export-credentials --profile default --format process
   ```

   - `region` is the region of the S3 bucket.
   - `credential_process` is a command that boto3 runs whenever it needs credentials. `aws configure export-credentials` prints the temporary credentials of your `aws login` session (the `default` profile) in the format boto3 expects. The full path to `aws` makes sure the command also works when Python is started from Jupyter or VS Code.

4. Save the file (in nano: `Ctrl + O`, `Enter`, then `Ctrl + X`) and test the profile:

   ```bash
   aws s3 ls s3://staywise-airbnb-dev-2026/airbnb/raw_data/ --profile notebook
   ```

   If the setup works, this lists `listings.csv`.

No AWS access keys or secrets are stored in the notebook, in this README or anywhere else in the repository.

### Step 5: Add the dataset

The dataset is not in this repository, so you need to add it yourself. There are two ways:

- **From Kaggle:** download `AB_NYC_2019.csv` from the [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data) page and save it as `data/listings.csv`.
- **From S3**, if you have access to the bucket:

  ```bash
  mkdir -p data
  aws s3 cp s3://staywise-airbnb-dev-2026/airbnb/raw_data/listings.csv data/listings.csv --profile notebook
  ```

### Step 6: Run the notebook

Open `notebooks/Airbnb_Price_Prediction.ipynb` in VS Code or Jupyter, select the `venv` kernel and choose **Run All**. A full run takes about a minute. The notebook:

1. uploads `data/listings.csv` to S3 and reads it back from S3,
2. explores, cleans and prepares the data,
3. trains the four models and logs each one to MLflow,
4. registers the best model as `staywise-price-model` and sets the alias `champion`.

It creates `mlflow.db` (the tracking database) and `mlruns/` (plots and saved models) in the project folder.

> **Notes**
> - The MLflow setup cell uses full paths for `mlflow.db` and `mlruns/` (`/Users/devbajaniya/airbnb-price-prediction/...`). If the project is in a different folder on your computer, update these two paths first.
> - To use your own S3 bucket, change `BUCKET` in the first code cell.
> - Each full run adds four new runs to the experiment and a new version of `staywise-price-model`, and moves the `champion` alias to the new version.

### Step 7: Open the MLflow UI

Run this from the project folder:

```bash
source venv/bin/activate
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 8080
```

Then open these pages in your browser:

| Page | Link |
|------|------|
| MLflow home | <http://localhost:8080> |
| Runs table of the experiment | <http://localhost:8080/#/experiments/1/runs> |
| `staywise-price-model` in the Model Registry | <http://localhost:8080/#/models/staywise-price-model> |

Port 8080 is used because macOS already uses port 5000 for AirPlay Receiver. Press `Ctrl + C` in the terminal to stop the server.

---

## 4. Repository Structure

```
airbnb-price-prediction/
├── data/                               # dataset, local only (not in Git)
│   ├── AB_NYC_2019_data.csv            # identical copy of listings.csv
│   └── listings.csv                    # file uploaded to S3 by the notebook
├── images/                             # screenshots used in this README
│   ├── mlflow_experiments.png
│   ├── mlflow_model_registry.png
│   ├── mlflow_run_metrics.png
│   └── s3_bucket.png
├── mlruns/                             # MLflow plots and saved models (not in Git)
├── notebooks/
│   └── Airbnb_Price_Prediction.ipynb   # main notebook: S3, EDA, cleaning, models, MLflow
├── venv/                               # Python virtual environment (not in Git)
├── .gitignore                          # files and folders Git should ignore
├── mlflow.db                           # MLflow tracking database and Model Registry (not in Git)
├── README.md
└── requirements.txt                    # Python packages
```

Items marked "not in Git" exist only on your computer and are excluded by `.gitignore`.

---

## 5. Workflow

1. **Load the data through S3.** Upload `data/listings.csv` to S3 with `boto3` (`s3.upload_file`), then read it back with `s3.get_object` and `pandas.read_csv`. The result has 48,895 rows and 16 columns.
2. **Exploratory data analysis.** Look at the price distribution, the average price by borough and by room type, a map of prices, and a correlation heatmap.
3. **Data cleaning.**
   - Drop `id`, `name`, `host_id`, `host_name` and `last_review`.
   - Fill missing `reviews_per_month` with 0 (no reviews yet).
   - Remove listings with `price == 0` and prices above the 99th percentile ($799).
   - Keep `minimum_nights <= 365`. This leaves 48,396 listings.
   - Create `log_price = log(1 + price)` to reduce the skew in price.
4. **Feature engineering.**
   - Drop `neighbourhood`, which has about 220 categories. Location is already covered by borough, latitude and longitude.
   - Add `dist_times_sq`, the approximate distance to Times Square in km.
   - One-hot encode `neighbourhood_group` and `room_type` (`drop_first=True`). This gives 14 features.
5. **Train/test split.** 80% for training (38,716 listings) and 20% for testing (9,680 listings), with `random_state=42`.
6. **Model training with MLflow.** Each model is trained in its own MLflow run:
   - Linear Regression (Pipeline with `StandardScaler`), the baseline
   - Random Forest (`n_estimators=100`)
   - Gradient Boosting (`n_estimators=200`)
   - Tuned Random Forest (`RandomizedSearchCV`: 6 combinations, 3-fold cross-validation)

   Each run logs:
   - its parameters;
   - the metrics `r2_log`, `mae_dollars` and `rmse_dollars` (the tuned run also logs `best_cv_r2`);
   - an *Actual vs Predicted* plot, plus a *Feature Importance* plot for tree models;
   - the model itself, with a signature and an input example.
7. **Model selection and registry.** `mlflow.search_runs` finds the run with the highest `r2_log`. Its model is registered as `staywise-price-model`, and the alias `champion` is set on that version. Finally, the model is loaded back by its alias to predict prices for five test listings.

---

## 6. Results

Scores on the test set (9,680 listings that the models never saw during training):

| Model | R² (log price) ↑ | MAE ($ per night) ↓ | RMSE ($ per night) ↓ |
|-------|-----------------:|--------------------:|---------------------:|
| **Tuned Random Forest** (best) | **0.643** | **42.44** | **74.81** |
| Random Forest | 0.628 | 43.18 | 74.98 |
| Gradient Boosting | 0.620 | 44.38 | 78.11 |
| Linear Regression (baseline) | 0.541 | 48.16 | 84.38 |

- **R² (log price):** the share of the variation in log price that the model explains (1.0 would be perfect).
- **MAE:** the average error in dollars per night.
- **RMSE:** like MAE, but large errors count more.

**Best model:** the Tuned Random Forest, registered in the MLflow Model Registry as **`staywise-price-model` version 1** with the alias **`champion`**. `RandomizedSearchCV` found these as the best settings: `n_estimators=200`, `max_depth=20`, `max_features='sqrt'` and `min_samples_leaf=1`, with a cross-validation R² of 0.644. In plain terms, its predictions are off by about $42 per night on average.

---

## 7. Screenshots

![Amazon S3 console showing the airbnb/raw_data/ folder in the staywise-airbnb-dev-2026 bucket](images/s3_bucket.png)

*Figure 1: The `airbnb/raw_data/` folder in the `staywise-airbnb-dev-2026` S3 bucket (region `us-east-2`), where `listings.csv` is stored.*

![MLflow UI showing the staywise-airbnb-price-prediction experiment](images/mlflow_experiments.png)

*Figure 2: The `staywise-airbnb-price-prediction` experiment in the MLflow UI, with the logged metrics `r2_log`, `mae_dollars`, `rmse_dollars` and `best_cv_r2`.*

![Metrics of the best MLflow run](images/mlflow_run_metrics.png)

*Figure 3: Metrics of the best run (Tuned Random Forest): `r2_log` 0.643, `mae_dollars` 42.44, `rmse_dollars` 74.81 and `best_cv_r2` 0.644.*

![staywise-price-model in the MLflow Model Registry](images/mlflow_model_registry.png)

*Figure 4: `staywise-price-model` version 1 in the MLflow Model Registry, with the alias `champion`.*

---

## 8. Key Insights

1. **Room type is the strongest signal.** In the best model, the most important feature is whether a listing is a private room instead of an entire home. Its importance is about 0.29, or about 0.34 together with the shared-room column. The EDA shows why: entire homes cost about $212 a night on average, private rooms about $90 and shared rooms about $70.

2. **Location comes next.**
   - The engineered distance to Times Square is the second most important feature (about 0.15), followed by longitude (about 0.14) and latitude (about 0.10).
   - Together, all location features account for about 44% of the importance.
   - Distance to Times Square ranks second in all three tree models, so the new feature was worth adding.
   - The borough columns matter little on their own, because the coordinates already say where a listing is. Manhattan is still the most expensive borough on average: about $197 a night, against $87 in the Bronx.

3. **Tree models beat Linear Regression.** All three tree models scored clearly higher than the linear baseline: R² 0.620–0.643 against 0.541. The best model's MAE is also about $5.70 (12%) lower. Linear Regression can only add up straight-line effects. For example, each extra kilometre from Times Square changes the predicted log price by the same amount everywhere and for every room type. Tree models can learn thresholds and combinations of features (for example, *an entire home close to Midtown*). That is how they capture the non-linear relationships between the features and price.

4. **Tuning gave only a small gain.** `RandomizedSearchCV` raised the Random Forest's R² from 0.628 to 0.643 and lowered MAE from $43.18 to $42.44, a gain of $0.74 per night. The cross-validation R² (0.644) is almost the same as the test R² (0.643), which suggests the tuned model generalises well to new listings. Better features (see [Limitations](#9-limitations)) would probably help more than further tuning.

5. **Expensive listings are underestimated.** In the *Actual vs Predicted* plots, almost all listings above about $300 a night sit below the red "perfect prediction" line, while many cheap listings are predicted slightly too high. The models pull predictions towards typical prices for two reasons: expensive listings are rare in the training data, and the data has nothing that marks a listing as luxury, such as its size, amenities or photos. These large misses on expensive listings are also why RMSE ($74.81) is much higher than MAE ($42.44).

---

## 9. Limitations

- **Missing listing details.** The data has no photos, size (bedrooms, bathrooms, floor area) or amenities, even though these strongly affect price. The models only see location, room type, availability, minimum nights and review activity.
- **Old, pre-COVID data.** The data is from 2019, before COVID-19 changed travel and short-term rental demand, so today's prices are likely to be different.
- **Top 1% of prices removed.** Listings above $799 a night (the 99th percentile) and listings priced at $0 were removed, so the model is not meant for luxury listings.
- **Rare expensive listings.** Even below $799, expensive listings are rare, so the models underestimate them (see [Key Insights](#8-key-insights)).
- **Small hyperparameter search.** Only 6 combinations were tried, to keep training time short.

---

## 10. AI Assistance

I used Claude (Anthropic's AI assistant) as a tutor and coding assistant for this project. It explained concepts such as MLflow tracking, the Model Registry, the log transform and cross-validation. It also helped me:
- restructure and comment the notebook;
- write and debug the MLflow tracking code;
- draft this README from my results.

All results in this README come from running the notebook in this repository, and I checked them in the MLflow UI.

---

## 11. References

- Dgomonov. (2019). *New York City Airbnb Open Data* [Data set]. Kaggle. https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data
- Inside Airbnb. (n.d.). *Get the data*. https://insideairbnb.com/get-the-data/
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
- MLflow. (n.d.). *MLflow Tracking*. MLflow documentation. https://mlflow.org/docs/latest/ml/tracking/
- MLflow. (n.d.). *MLflow Model Registry*. MLflow documentation. https://mlflow.org/docs/latest/ml/model-registry/
- Amazon Web Services. (n.d.). *Credentials*. Boto3 documentation. https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html
- Amazon Web Services. (n.d.). *S3 client*. Boto3 documentation. https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/s3.html
- Amazon Web Services. (n.d.). *login*. AWS CLI Command Reference. https://docs.aws.amazon.com/cli/latest/reference/login/
- Amazon Web Services. (n.d.). *configure export-credentials*. AWS CLI Command Reference. https://docs.aws.amazon.com/cli/latest/reference/configure/export-credentials.html
