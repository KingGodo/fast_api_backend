from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import pickle

# ============================
# Load Trained Model
# ============================
with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

# ============================
# FastAPI Initialization
# ============================
app = FastAPI(
    title="Loan Default Prediction API",
    description="API for predicting default risk in the informal sector using ML model.",
    version="1.0.0"
)

# ============================
# CORS Middleware
# ============================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # allow all frontends (React, Next.js, mobile apps, etc.)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================
# Input Schema (Pydantic)
# ============================
class LoanApplication(BaseModel):
    age: int
    gender: str
    marital_status: str
    education_level: str
    business_type: str
    monthly_income: float
    loan_amount: float
    interest_rate: float
    repayment_period_months: int
    previous_loans: int
    previous_defaults: int

# ============================
# Prediction Endpoint
# ============================
@app.post("/predict")
def predict_default(data: LoanApplication):
    # Convert input to DataFrame for model
    df = pd.DataFrame([data.dict()])

    # Predict class
    prediction = model.predict(df)[0]

    # Predict probability of default
    probability = model.predict_proba(df)[0][1]

    return {
        "default_prediction": int(prediction),
        "default_probability": round(float(probability), 4)
    }


# ============================
# Simple root endpoint
# ============================
@app.get("/")
def root():
    return {"message": "Loan Default Prediction API is running"}
