# 🧪 MLflow & DagsHub Demo

A hands-on tutorial project demonstrating **experiment tracking**, **model management**, and **remote logging** using [MLflow](https://mlflow.org/) and [DagsHub](https://dagshub.com/). The project uses an imbalanced binary classification problem as the use case, comparing multiple ML models and resampling strategies.

---

## 📁 Project Structure

```
MLFlow_dogshub_demo/
│
├── first_experiment.ipynb          # Intro: basic MLflow tracking with Logistic Regression
├── ml_flow_binary_classification.ipynb  # Compare 4 models with MLflow logging
├── ml_flow_dagshub.ipynb           # Remote tracking via DagsHub integration
├── ml_flow_model_management.ipynb  # Model registry, versioning & production promotion
├── gitignore.txt                   # Git ignore rules for Python projects
└── README.md
```

---

## 🚀 What This Project Covers

### 1. `first_experiment.ipynb`
- Setting up MLflow tracking server locally (`http://127.0.0.1:5000`)
- Logging parameters, metrics, and a trained model
- Registering a model to the MLflow Model Registry

### 2. `ml_flow_binary_classification.ipynb`
- Training and comparing **4 classifiers** on an imbalanced dataset:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - XGBoost + SMOTETomek (class imbalance handling)
- Logging all runs to a named MLflow experiment (`Anomaly Detection`)
- Tracking metrics: accuracy, recall (class 0 & 1), macro F1-score

### 3. `ml_flow_dagshub.ipynb`
- Integrating MLflow with **DagsHub** for remote experiment tracking
- Authenticating via environment variables
- Running the same 4-model comparison with remote logging

### 4. `ml_flow_model_management.ipynb`
- Registering the best model (`XGB-Smote`) to the MLflow Model Registry
- Loading a registered model by version URI
- Promoting a model from **challenger → champion** using `MlflowClient.copy_model_version()`
- Loading the production model for inference

---

## 📊 Dataset

A synthetic imbalanced binary classification dataset generated using `sklearn.datasets.make_classification`:

| Property | Value |
|---|---|
| Samples | 1,000 |
| Features | 10 (2 informative, 8 redundant) |
| Class distribution | 90% class 0 / 10% class 1 |
| Resampling | SMOTETomek (balanced to ~619 / 619) |

---

## 📈 Model Results Summary

| Model | Accuracy | Recall (Class 1) | Macro F1 |
|---|---|---|---|
| Logistic Regression | 0.92 | 0.50 | 0.75 |
| Random Forest | 0.96 | 0.67 | 0.88 |
| XGBoost | 0.98 | 0.80 | 0.93 |
| XGBoost + SMOTETomek | 0.96 | **0.83** | **0.90** |

> ✅ XGBoost with SMOTETomek achieves the best recall on the minority class — critical for anomaly detection tasks.

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.8+
- pip

### Install Dependencies

```bash
pip install mlflow scikit-learn xgboost imbalanced-learn dagshub numpy
```

### Start Local MLflow Tracking Server

```bash
mlflow ui --port 5000
```

Then open [http://localhost:5000](http://localhost:5000) in your browser.

---

## 🌐 DagsHub Integration

To use remote tracking via DagsHub:

1. Create a free account at [dagshub.com](https://dagshub.com)
2. Create a new repository and link it
3. Set your credentials as environment variables:

```python
import os
os.environ['MLFLOW_TRACKING_USERNAME'] = 'your_username'
os.environ['MLFLOW_TRACKING_PASSWORD'] = 'your_token'
os.environ['MLFLOW_TRACKING_URI']      = 'https://dagshub.com/<user>/<repo>.mlflow'
```

Or use the `dagshub` SDK for automatic setup:

```python
import dagshub
dagshub.init(repo_owner='your_username', repo_name='your_repo', mlflow=True)
```

---

## 🗂️ Model Registry Workflow

```
Train Model  →  Log Run  →  Register Model  →  Assign Alias (challenger)
                                                        ↓
                                          Evaluate & Promote to (champion)
                                                        ↓
                                          Load Production Model for Inference
```

```python
# Load production model
prod_model_uri = "models:/anomaly-detection-prod@champion"
loaded_model = mlflow.xgboost.load_model(prod_model_uri)
```

---

## 📚 References

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)
- [DagsHub MLflow Integration](https://dagshub.com/docs/integration_guide/mlflow_tracking/)
- [imbalanced-learn SMOTETomek](https://imbalanced-learn.org/stable/references/generated/imblearn.combine.SMOTETomek.html)

---

## 👤 Author

**Musawir456** — [GitHub](https://github.com/Musawir456)

---

