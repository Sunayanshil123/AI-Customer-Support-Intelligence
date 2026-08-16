# E-Commerce Support Intelligence — AI/ML Portfolio Project

An end-to-end NLP application that classifies e-commerce customer-support tickets and converts predictions into operational triage decisions.

## Stack
- Python
- scikit-learn
- TF-IDF
- Logistic Regression
- FastAPI
- HTML/CSS/JavaScript

## Architecture
Customer Ticket → TF-IDF → Logistic Regression → Intent + Confidence → Priority/Sentiment → Recommended Action → FastAPI → Dashboard

## Intents
delivery_issue, damaged_product, refund_request, payment_issue, cancellation, product_question

## Run on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r backend/requirements.txt
python backend/train.py
uvicorn backend.app.main:app --reload
```

Open `http://127.0.0.1:8000/docs`.

Then open `frontend/index.html`.

## GitHub-ready upgrades
For a stronger internship portfolio, next add a larger dataset, cross-validation, confusion matrix, automated tests, Docker, model versioning, monitoring, and deployment.
