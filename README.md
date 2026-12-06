# End-to-End ML System for Hospital Readmission Risk Prediction

**Open-source MLOps reference pipeline that predicts the risk of 30-day hospital readmission for diabetic patients — from raw clinical data to a monitored FastAPI service in Docker.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-UCI%20Diabetes%20130--US%20Hospitals-6B2FA0)
![Domain](https://img.shields.io/badge/domain-healthcare%20AI-D6247A)

> ⚠️ **Medical disclaimer — research and education use only.**
> This project is **not a medical device** and has not been clinically validated. Its outputs must not be used to make diagnostic or treatment decisions for real patients. It is trained on a public, de-identified dataset (US hospitals, 1999–2008); no real patient data is stored in this repository.

## Who is this for?

| Audience | What you get |
|---|---|
| **Hospitals, care-coordination & quality teams** | A transparent example of how a 30-day readmission risk score is built, evaluated and served — useful to discuss discharge planning, follow-up prioritisation and readmission-reduction programmes. |
| **Clinical data scientists & health-data teams** | A reproducible baseline on imbalanced clinical tabular data, with model comparison and **recall-oriented threshold tuning** (missing a high-risk patient costs more than a false alert). |
| **ML engineers & developers** | A production-style template: scikit-learn `Pipeline`, FastAPI `/predict` endpoint, Docker image, Pytest suite, prediction logging and a monitoring summary endpoint. |

## Quickstart (5 minutes)

```bash
pip install -r requirements.txt
# place diabetic_data.csv and IDS_mapping.csv in data/raw/
python src/train.py
docker build -t hospital-readmission-api .
docker run --rm -p 8000:8000 hospital-readmission-api
# then open http://127.0.0.1:8000/docs
```

## Responsible AI notes

* **Performance is a baseline**: ROC-AUC ≈ 0.67 (see *Model Results* below) — typical of readmission models on this dataset, and not sufficient for unsupervised clinical use.
* **External validity**: data come from US hospitals (1999–2008); coding practices and care pathways differ in other countries and periods. Any local use requires re-training and validation on local data.
* **Calibration and fairness** (age, sex, race subgroups) are not yet evaluated — listed in *Next Steps*.
* For clinical prediction research, reporting should follow the **TRIPOD+AI** guideline: https://www.tripod-statement.org

Dataset: [Diabetes 130-US Hospitals for Years 1999–2008 — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

**Keywords:** hospital readmission · 30-day readmission · readmission risk prediction · clinical decision support · healthcare machine learning · medical AI · diabetes · EHR tabular data · imbalanced classification · MLOps · FastAPI · Docker · model monitoring

### 🇫🇷 En bref

Système de **machine learning** de bout en bout qui prédit le **risque de réadmission hospitalière à 30 jours** de patients diabétiques (données de 130 hôpitaux américains) : préparation des données, comparaison de modèles, ajustement du seuil pour mieux détecter les patients à risque, **API FastAPI**, **Docker**, tests et monitoring. Projet de recherche et d'enseignement — **pas un dispositif médical**.

**Mots-clés :** machine learning · apprentissage automatique · IA médicale · IA en santé · hôpital · réadmission hospitalière · prédiction du risque · aide à la décision clinique · data science santé · diabète · MLOps · Python

End-to-end machine learning project for predicting hospital readmission risk using clinical tabular data.

The objective is to predict whether a diabetic patient is at risk of being readmitted to the hospital within 30 days.

This project is structured as a production-oriented machine learning workflow, including exploratory analysis, preprocessing, model training, API serving, Docker support, automated tests, and basic monitoring.

---

## Project Overview

This project covers the full machine learning workflow:

* exploratory data analysis
* missing values handling
* binary target creation
* feature selection
* preprocessing pipeline
* baseline model training
* model comparison
* threshold tuning
* model saving and prediction script
* FastAPI prediction endpoint
* Docker containerization
* automated tests
* basic prediction monitoring

The goal is not only to train a model, but to build a clean and reusable ML system.

---

## Dataset

The dataset used is:

**Diabetes 130-US Hospitals for Years 1999-2008**

Source: UCI Machine Learning Repository

The dataset contains hospital records of diabetic patients collected from 130 US hospitals between 1999 and 2008.

The original target column is:

```text
readmitted
```

It contains three possible values:

```text
NO
>30
<30
```

For this project, the target was converted into a binary classification problem:

```python
target = 1 if readmitted == "<30" else 0
```

Meaning:

* `0`: patient not readmitted within 30 days
* `1`: patient readmitted within 30 days

The dataset is not stored directly in this repository.

Expected local files:

```text
data/raw/diabetic_data.csv
data/raw/IDS_mapping.csv
```

---

## Project Structure

```text
End-to-End-ML-System-for-Hospital-Readmission-Risk-Prediction/
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── monitoring/
│
├── notebooks/
│   └── 01_exploratory_data_analysis.ipynb
│
├── reports/
│   └── results_report.md
│
├── src/
│   ├── config.py
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── compare_models.py
│   ├── threshold_tuning.py
│   └── monitoring.py
│
├── tests/
│   ├── test_preprocessing.py
│   └── test_api.py
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── Makefile
├── requirements.txt
└── README.md
```

---

## Exploratory Data Analysis

The exploratory analysis is available in:

```text
notebooks/01_exploratory_data_analysis.ipynb
```

The analysis includes:

* dataset inspection
* missing values analysis
* target distribution analysis
* numerical feature analysis
* categorical feature analysis
* feature selection for the first baseline model

The binary target is highly imbalanced:

| Class | Meaning                       | Proportion |
| ----- | ----------------------------- | ---------: |
| 0     | Not readmitted within 30 days |     88.84% |
| 1     | Readmitted within 30 days     |     11.16% |

Because of this imbalance, accuracy alone is not sufficient. The project focuses on precision, recall, F1-score, ROC-AUC, and the confusion matrix.

---

## Preprocessing

The preprocessing logic is implemented in:

```text
src/data_preprocessing.py
```

The preprocessing includes:

* replacing missing values encoded as `"?"`
* removing columns with too many missing values
* removing sensitive or non-informative columns
* creating the binary target
* selecting features for the baseline model
* separating features and target
* identifying numerical and categorical variables

Numerical features are standardized with `StandardScaler`.

Categorical features are encoded with `OneHotEncoder`.

The preprocessing and model are combined inside a scikit-learn `Pipeline`.

---

## Model Training

The baseline training script is:

```text
src/train.py
```

It performs:

* data loading
* preprocessing
* train/test split
* baseline model training
* model evaluation
* model saving

The baseline model is a Logistic Regression model with class balancing.

Run training with:

```bash
python src/train.py
```

or, if `make` is available:

```bash
make train
```

The trained model is saved locally in:

```text
models/baseline_logistic_regression.joblib
```

A metadata file is also saved locally:

```text
models/model_metadata.joblib
```

---

## Model Results

Several models were compared using the same preprocessing strategy.

| Model               | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |    0.665 |     0.181 |  0.568 |    0.275 |   0.668 |
| Random Forest       |    0.677 |     0.183 |  0.548 |    0.275 |   0.670 |
| Gradient Boosting   |    0.888 |     0.458 |  0.010 |    0.019 |   0.671 |

Logistic Regression and Random Forest produced similar results.

Gradient Boosting achieved high accuracy but very low recall, meaning that it failed to detect most high-risk patients.

Because this is an imbalanced healthcare problem, recall is especially important. At this stage, Logistic Regression remains a strong baseline.

---

## Threshold Tuning

Threshold tuning was performed on the Logistic Regression baseline.

The default classification threshold is `0.50`.

A lower threshold can increase recall, meaning that more high-risk patients are detected, but it also increases false positives.

| Threshold | Accuracy | Precision | Recall | F1-score | False Positives | False Negatives | True Positives |
| --------: | -------: | --------: | -----: | -------: | --------------: | --------------: | -------------: |
|      0.45 |    0.548 |     0.158 |  0.706 |    0.259 |            8523 |             668 |           1603 |
|      0.50 |    0.665 |     0.181 |  0.568 |    0.275 |            5840 |             980 |           1291 |
|      0.55 |    0.748 |     0.203 |  0.430 |    0.276 |            3840 |            1294 |            977 |

A threshold of `0.45` increases recall to approximately `0.706`, detecting more high-risk patients at the cost of more false positives.

---

## Prediction Script

The prediction script is:

```text
src/predict.py
```

It loads the saved model and runs predictions on a small sample of patients.

Run it with:

```bash
python src/predict.py
```

or:

```bash
make predict
```

---

## API Usage

A FastAPI application was created in:

```text
api/main.py
```

Start the API locally with:

```bash
python -m uvicorn api.main:app --reload
```

or:

```bash
make api
```

Then open:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

| Endpoint              | Method | Description                         |
| --------------------- | ------ | ----------------------------------- |
| `/`                   | GET    | Checks that the API is running      |
| `/health`             | GET    | Checks whether the model is loaded  |
| `/sample-patient`     | GET    | Returns one example patient         |
| `/predict`            | POST   | Predicts readmission risk           |
| `/monitoring/summary` | GET    | Returns basic monitoring statistics |

Example prediction response:

```json
{
  "risk_score": 0.37,
  "prediction": 0,
  "risk_label": "low_risk",
  "threshold": 0.45
}
```

---

## Docker Usage

Docker support was added to run the FastAPI app in a reproducible environment.

Before building the Docker image, train the model locally:

```bash
python src/train.py
```

Build the Docker image:

```bash
docker build -t hospital-readmission-api .
```

Run the container:

```bash
docker run --rm -p 8000:8000 hospital-readmission-api
```

Then open:

```text
http://127.0.0.1:8000/docs
```

The Dockerized API was tested locally with:

* `GET /health`
* `GET /sample-patient`
* `POST /predict`

---

## Tests

Automated tests were added using Pytest.

Test files:

```text
tests/test_preprocessing.py
tests/test_api.py
```

The tests check:

* preprocessing output shapes
* target values
* feature lists
* duplicate feature detection
* FastAPI health endpoint
* sample patient endpoint
* prediction endpoint

Run tests with:

```bash
pytest
```

or:

```bash
make test
```

---

## Basic Monitoring

A basic monitoring module was added in:

```text
src/monitoring.py
```

Each call to `/predict` logs useful prediction information into:

```text
monitoring/predictions_log.csv
```

The log includes:

* timestamp
* risk score
* prediction
* risk label
* threshold
* selected patient features

The endpoint:

```text
GET /monitoring/summary
```

returns summary statistics such as:

* number of predictions
* average risk score
* high-risk prediction rate
* low-risk prediction rate
* average threshold used

The prediction log file is ignored by Git because it is generated locally.

---

## Makefile Commands

A `Makefile` was added to simplify common commands.

Available commands:

```bash
make install
make preprocess
make train
make predict
make compare
make threshold
make test
make api
make docker-build
make docker-run
```

If `make` is not installed, the equivalent Python and Docker commands can still be run manually.

---

## Detailed Report

A complete technical report is available here:

```text
reports/results_report.md
```

It includes detailed explanations of:

* exploratory data analysis
* preprocessing choices
* model comparison
* threshold tuning
* API usage
* Docker support
* tests
* monitoring
* limitations
* future improvements

---

## Skills Demonstrated

This project demonstrates skills in:

* Python
* Pandas
* NumPy
* Scikit-learn
* exploratory data analysis
* data preprocessing
* feature selection
* machine learning pipelines
* imbalanced classification
* model evaluation
* model comparison
* threshold tuning
* FastAPI
* Docker
* Pytest
* API testing
* basic ML monitoring
* Git and GitHub
* project documentation

---

## Current Status

The current version includes:

* exploratory data analysis
* reusable preprocessing script
* baseline training script
* prediction script
* model comparison script
* threshold tuning script
* FastAPI application
* Docker support
* automated tests
* basic prediction monitoring
* detailed results report
* Makefile shortcuts

---

## Next Steps

Possible next improvements include:

* training models on the full dataset
* improving diagnosis code feature engineering
* adding hyperparameter tuning
* adding model calibration
* adding GitHub Actions for continuous testing
* deploying the API online

---

## Contributing

Issues and pull requests are welcome — in particular on calibration, fairness analysis, explainability (SHAP) and CI with GitHub Actions. Clinicians' feedback on the use case and thresholds is especially valuable.

## Citation

If you use this project in research or teaching, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub button **"Cite this repository"**).

## Credits

Original author: **Ziyad M'ghari (Ziyad Mghari)** — Data Science & Machine Learning, M1 Mathematics & Statistical Learning, Université Paris-Saclay.

* LinkedIn: https://www.linkedin.com/in/ziyad-m%E2%80%99ghari-37aa0627a/
* GitHub: https://github.com/Ziyad-Mghari
* Original repository: https://github.com/Ziyad-Mghari/End-to-End-ML-System-for-Hospital-Readmission-Risk-Prediction
