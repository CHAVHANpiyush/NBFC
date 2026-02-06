from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import joblib
import pandas as pd
import requests

# ----------------------------
# Load ML model and features
# ----------------------------
model = joblib.load("credit_score_model.pkl")
features = joblib.load("model_features.pkl")

# ----------------------------
# FastAPI app
# ----------------------------
app = FastAPI(title="Credit Score Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Schemas
# ----------------------------
class CustomerData(BaseModel):
    data: dict

class ChatRequest(BaseModel):
    question: str
    credit_score: float
    reasoning: list

# ----------------------------
# Ollama config (OFFLINE)
# ----------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"   # or "mistral" if you prefer

def query_ollama(prompt: str):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        data = response.json()
        return data.get("response", "⚠️ No response from Ollama.")
    except Exception as e:
        return f"⚠️ Ollama error: {str(e)}"

# ----------------------------
# Routes
# ----------------------------
@app.get("/api")
def home():
    return {"message": "Credit Score Prediction API is running!"}

@app.post("/predict")
def predict_credit_score(customer: CustomerData):
    df = pd.DataFrame([customer.data])

    for col in features:
        if col not in df.columns:
            df[col] = 0

    df = df[features]

    prob_good = 1 - model.predict_proba(df)[0][1]
    credit_score = prob_good * 900

    coef = model.coef_[0]
    intercept = model.intercept_[0]
    contrib = df.values[0] * coef
    scale_factor = credit_score / (intercept + contrib.sum())
    contrib_scaled = contrib * scale_factor

    reasoning = []
    for f, val, c in zip(features, df.values[0], contrib_scaled):
        direction = "increase" if c > 0 else "decrease"
        reasoning.append({
            "feature": f,
            "value": float(val),
            "contribution": float(round(c, 3)),
            "effect": direction
        })

    return {
        "credit_score": round(float(credit_score), 2),
        "reasoning": reasoning
    }

@app.post("/chat")
def chat(req: ChatRequest):
    top_reasons = sorted(
        req.reasoning,
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )[:5]

    reason_text = "\n".join(
        f"- {r['feature']} ({r['effect']})"
        for r in top_reasons
    )

    prompt = f"""
You are a financial credit assistant for an NBFC.

Credit Score: {req.credit_score}

Key contributing factors:
{reason_text}

User question:
"{req.question}"

Explain clearly in simple language.
Do NOT calculate scores.
Give practical improvement advice.
"""

    reply = query_ollama(prompt)
    return {"reply": reply}

# ----------------------------
# Serve frontend LAST
# ----------------------------
app.mount("/", StaticFiles(directory="static", html=True), name="static")