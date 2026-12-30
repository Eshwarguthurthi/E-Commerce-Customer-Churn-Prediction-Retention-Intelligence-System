# E-Commerce Customer Churn Prediction

Predicts whether an online shopping customer is likely to leave, so a retention team can act early. It covers the full path from raw data to a tested prediction API.

Built with Python, Pandas, Scikit-learn, FastAPI, Pydantic and Docker.

## Data

The [E-commerce Customer Churn dataset](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction) from Kaggle: 5,630 customers and 20 columns, of whom 16.8% churned.

## Results

Scores on a 20% test split, from `data/processed/model_comparison.csv`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 88.9% | 73.0% | 54.2% | 62.2% | 0.890 |
| Decision Tree | 96.7% | 89.2% | 91.6% | 90.4% | 0.947 |
| Random Forest | 97.1% | 98.8% | 83.7% | 90.6% | 0.999 |
| Gradient Boosting | 92.0% | 82.5% | 66.8% | 73.8% | 0.945 |

Random Forest was then tuned with randomized search. How long a customer has been with the company (tenure) was the most important feature.

**These scores are probably optimistic.** The dataset repeats some customers under different IDs: 194 of the 1,126 test rows also appear in the training data. Removing duplicates before splitting is the next improvement.

## Project layout

| Folder | Contents |
|---|---|
| `notebooks/` | Data understanding, cleaning, exploration and model experiments |
| `src/` | Feature engineering, training, evaluation and prediction |
| `api/` | FastAPI app with input checks |
| `artifacts/` | Saved model pipelines |
| `tests/` | API tests, including invalid input |

## Run the API

With Docker:

```
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

Without Docker (Python 3.13):

```
pip install -r requirements.txt
cd api
uvicorn main:app
```

Then open http://localhost:8000/docs. `POST /predict` returns a prediction for one customer, and `GET /health` shows whether the model loaded.

To train the models again, run `python src/train.py` from the project folder.
