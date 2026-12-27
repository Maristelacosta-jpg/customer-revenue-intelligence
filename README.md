# customer-revenue-intelligence
Criar repositório público para projeto de churn
# Customer Revenue Intelligence

Customer churn analytics and revenue-risk dashboard built for a professional data portfolio.

## Business problem

Companies need to identify customers likely to cancel and quantify the expected impact on recurring revenue. This project demonstrates an end-to-end analytics workflow:

- SQL-ready customer dataset
- Exploratory analytics
- Logistic Regression and Random Forest benchmark
- Churn probability scoring
- Priority list for retention campaigns
- Interactive BI dashboard
- Reproducible Docker deployment

## Dashboard
The dashboard highlights customer volume, churn rate, monthly revenue, at-risk revenue, churn by contract type and model performance.

![Customer Revenue Intelligence dashboard](assets/dashboard.png)

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

Open `http://localhost:8501`.

## Run with Docker

```bash
docker build -t customer-revenue-intelligence .
docker run --rm -p 8501:8501 customer-revenue-intelligence
```

## Project structure

```text
app.py                 Interactive dashboard
src/data.py            Deterministic synthetic data generator
src/train.py           Model benchmark and scoring
tests/test_project.py  Unit tests
sql/analysis.sql       Reusable portfolio SQL queries
data/                  Generated data and metrics
models/                Trained model artifact
```

## Methods

The project compares Logistic Regression and Random Forest using:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC
- Average precision

The model with the strongest ROC-AUC is saved and used to rank customers for retention actions.

## Data disclosure

The repository includes a deterministic synthetic customer dataset for reproducible demonstration. It does not contain real customer or personal data. A production implementation should validate this approach against an authorized source and review for leakage and bias.

## Next improvements

- Add PostgreSQL and dbt
- Add time-based validation
- Calibrate probabilities
- Track experiments with MLflow
- Integrate retention campaign metrics
- Deploy using Streamlit Community Cloud or Azure
