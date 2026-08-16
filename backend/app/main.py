from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .predictor import SupportPredictor

app = FastAPI(title="E-Commerce Support Intelligence API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = SupportPredictor()

class Ticket(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "E-Commerce Support Intelligence API", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "healthy", "model": predictor.model_name}

@app.post("/predict")
def predict(ticket: Ticket):
    return predictor.predict(ticket.text)
