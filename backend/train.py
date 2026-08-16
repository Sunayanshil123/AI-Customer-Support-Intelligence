from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "support_tickets.csv"
MODEL = BASE / "model" / "support_model.joblib"

df = pd.read_csv(DATA)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["intent"],
    test_size=0.25,
    random_state=42,
    stratify=df["intent"],
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("clf", LogisticRegression(
        max_iter=2000,
        random_state=42
    )),
])

pipeline.fit(X_train, y_train)
pred = pipeline.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred))

MODEL.parent.mkdir(exist_ok=True)
joblib.dump(pipeline, MODEL)
print("Model saved to:", MODEL)
