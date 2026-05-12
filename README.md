# DemandCast AI

Enterprise Supply Chain Demand Forecasting Platform using Machine Learning, Deep Learning, Explainable AI, Monitoring Pipelines, and Production-Ready APIs.

---

# Project Overview

DemandCast AI is an end-to-end intelligent demand forecasting system developed for retail and supply chain optimization.

The platform predicts future product demand using advanced forecasting models including:

- XGBoost
- LSTM Networks
- Temporal Fusion Transformer (TFT)

The project also includes:

- Explainable AI using SHAP
- Forecast monitoring systems
- Drift detection pipelines
- Automated retraining
- FastAPI backend services
- Interactive Streamlit dashboards
- Docker deployment support

This project simulates a real-world enterprise forecasting system used in logistics, retail, and supply chain industries.

---

# Key Features

## Forecasting Models

- XGBoost Forecasting
- LSTM Time-Series Prediction
- Temporal Fusion Transformer (TFT)

## Feature Engineering

- Lag Features
- Rolling Statistics
- Time-Based Features
- Seasonal Trend Learning

## Explainable AI

- SHAP Feature Importance
- Forecast Interpretability
- Prediction Transparency

## Monitoring System

- WMAPE Tracking
- RMSE Monitoring
- Forecast Drift Detection
- Error Analysis

## Automated Retraining

- Performance Degradation Detection
- Automatic Model Retraining
- Model Persistence

## Backend APIs

- FastAPI Production APIs
- Swagger Documentation
- Real-Time Forecast Endpoints

## Interactive Dashboard

- Enterprise UI
- Forecast Visualization
- Inventory Risk Analytics
- Demand Distribution Analysis
- KPI Monitoring

## Deployment

- Docker Containerization
- Cloud Deployment Ready

---

# Dashboard Preview

## Main Forecast Dashboard

![Dashboard](assets/dashboard_main.png)

---

## Analytics and Risk Monitoring

![Analytics](assets/dashboard_analytics.png)

---

# Project Architecture

```text
DemandCast_AI/
│
├── backend/
│   ├── app.py
│   ├── routes/
│   ├── services/
│   └── utils/
│
├── data/
│   └── raw/
│
├── explainability/
│   └── shap_analysis.py
│
├── frontend/
│   └── dashboard.py
│
├── models/
│   ├── xgboost_model.py
│   ├── lstm_model.py
│   └── tft_model.py
│
├── monitoring/
│   ├── metrics.py
│   └── drift_detection.py
│
├── notebooks/
│   ├── eda.py
│   └── feature_engineering.py
│
├── processed/
│
├── retraining/
│   └── retrain_pipeline.py
│
├── saved_models/
│
├── docker/
│   └── Dockerfile
│
├── requirements.txt
├── README.md
├── .dockerignore
└── .gitignore
```

---

# Dataset

Dataset Used:
M5 Forecasting – Accuracy Dataset

Dataset Files:

- calendar.csv
- sales_train_validation.csv
- sell_prices.csv

Dataset Source:

https://www.kaggle.com/competitions/m5-forecasting-accuracy

---

# Technologies Used

## Programming Language

- Python

## Machine Learning

- XGBoost
- Scikit-learn

## Deep Learning

- PyTorch
- LSTM
- Temporal Fusion Transformer

## Explainable AI

- SHAP

## Backend

- FastAPI
- Uvicorn

## Frontend

- Streamlit
- Plotly

## Monitoring

- Drift Detection
- Retraining Pipelines

## Deployment

- Docker

---

# Exploratory Data Analysis

The project performs:

- Sales Trend Analysis
- Missing Value Inspection
- Seasonal Pattern Analysis
- Demand Distribution Analysis
- Forecast Visualization

---

# Feature Engineering

Generated forecasting features include:

## Time Features

- Day
- Month
- Year
- Week
- Weekday

## Lag Features

- lag_7
- lag_28

## Rolling Features

- rolling_mean_7
- rolling_std_7

These features improve forecasting performance and temporal learning.

---

# Machine Learning Model

## XGBoost Forecasting

XGBoost is used as the primary baseline forecasting model.

### Features

- Fast Training
- Strong Accuracy
- Feature Importance
- Robust Forecasting

### Metrics

- MAE
- RMSE
- WMAPE

---

# Deep Learning Models

## LSTM Forecasting

LSTM networks are used for sequential time-series demand prediction.

### Capabilities

- Long-Term Dependency Learning
- Sequential Pattern Recognition
- Demand Forecasting

---

## Temporal Fusion Transformer (TFT)

TFT is implemented for advanced multi-horizon forecasting.

### Features

- Attention Mechanism
- Multi-Horizon Forecasting
- Temporal Feature Learning
- State-of-the-Art Time-Series Architecture

---

# Explainable AI

SHAP analysis is implemented for forecast explainability.

### SHAP Features

- Feature Importance Analysis
- Forecast Transparency
- Demand Influence Visualization

Generated Outputs:

- SHAP Summary Plots
- SHAP Feature Graphs

---

# FastAPI Backend

Production-ready forecasting APIs built using FastAPI.

## API Endpoints

### Home Endpoint

GET /

### Health Check

GET /health

### Forecast Endpoint

POST /forecast

### Model Information

GET /model-info

---

# Monitoring and Drift Detection

The monitoring system continuously tracks:

- Forecast Accuracy
- WMAPE
- RMSE
- Forecast Drift
- Prediction Errors

Drift detection automatically identifies unstable forecasting behavior.

---

# Automated Retraining Pipeline

The retraining pipeline:

- Detects performance degradation
- Retrains forecasting models
- Saves updated models
- Maintains forecasting stability

Saved Models:

- Joblib Serialization
- Persistent Model Storage

---

# Docker Deployment

The project supports Docker-based deployment.

## Docker Features

- Portable Deployment
- Environment Consistency
- Production Deployment Support

---

# Installation

## Clone Repository

```bash
git clone https://github.com/Rouman03/DemandCast_AI.git
```

---

## Navigate to Project

```bash
cd DemandCast_AI
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

---

## Activate Environment

### Windows

```bash
venv\Scripts\activate
```

### Mac/Linux

```bash
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Running the Project

## Run FastAPI Backend

```bash
uvicorn backend.app:app --reload
```

Backend:
http://127.0.0.1:8000

Swagger Docs:
http://127.0.0.1:8000/docs

---

## Run Streamlit Dashboard

```bash
streamlit run frontend/dashboard.py
```

---

# Docker Commands

## Build Docker Image

```bash
docker build -f docker/Dockerfile -t demandcast-ai .
```

---

## Run Docker Container

```bash
docker run -p 8000:8000 demandcast-ai
```

---

# Results

The forecasting system successfully:

- Improved forecasting accuracy
- Learned seasonal demand patterns
- Generated explainable forecasts
- Automated monitoring workflows
- Implemented retraining pipelines

---

# Future Improvements

Future enhancements may include:

- Real-Time Forecast Streaming
- Multi-Store Forecasting
- Reinforcement Learning Optimization
- Forecast Anomaly Detection
- Graph Neural Networks
- Live Competitor Pricing Integration

---

# Author

Rouman Syed

Artificial Intelligence and Machine Learning Project

Demand Forecasting and Supply Chain Optimization System
