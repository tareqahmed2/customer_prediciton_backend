from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.ml_pipeline import prepare_pipeline, cluster_customers
from app.database import get_customers
import pandas as pd
import joblib
import os

app = FastAPI()

# ---------------- Enable CORS ----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for testing
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ---------------- Load or Train Model ----------------
try:
    if os.path.exists("model.pkl"):
        model = joblib.load("model.pkl")
        print("✅ Model loaded from file.")
    else:
        df = get_customers()
        model = prepare_pipeline(df)
        joblib.dump(model, "model.pkl")
        print("✅ Model trained and saved.")
except Exception as e:
    print("❌ Error while preparing model:", e)

# ---------------- Endpoints ----------------
@app.get("/")
def root():
    return {"message": "Hello, FastAPI is running!"}

@app.post("/predict")
def predict_customer(data: dict):
    try:
        df_input = pd.DataFrame([{
            "age": float(data["age"]),
            "annual_income": float(data["annual_income"]),
            "spending_score": float(data["spending_score"]),
            "gender": str(data["gender"]),
            "region": str(data["region"]).capitalize()
        }])

        pred = model.predict(df_input)
        return {"prediction": int(pred[0])}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/cluster")
def get_clusters():
    try:
        df = get_customers()
        labels, db_labels = cluster_customers(df)
        return {"kmeans_labels": labels.tolist(), "dbscan_labels": db_labels.tolist()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Clustering error: {str(e)}")
# ---------------- Customers Options for Form ----------------
@app.get("/customers-options")
def get_customers_options():
    try:
        df = get_customers()
        return {
            "ages": sorted(df['age'].dropna().unique().tolist()),
            "genders": sorted(df['gender'].dropna().unique().tolist()),
            "regions": sorted(df['region'].dropna().unique().tolist())
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching options: {str(e)}")