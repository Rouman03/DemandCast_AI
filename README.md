# DemandCast AI – Intelligent Supply Chain Demand Forecasting System

## Project Overview

DemandCast AI is an end-to-end AI-powered supply chain demand forecasting platform designed to improve inventory planning, retail demand prediction, and supply chain decision-making.

The system uses advanced Machine Learning and Deep Learning models including XGBoost, LSTM, and Temporal Fusion Transformer (TFT) to generate accurate multi-horizon demand forecasts.

The platform also includes explainable AI using SHAP, monitoring systems, drift detection, automated retraining pipelines, FastAPI backend services, interactive Streamlit dashboards, and Docker-based deployment support.

This project simulates a real-world enterprise forecasting system used in retail and logistics industries.

---

# Problem Statement

Traditional demand forecasting systems based on moving averages and statistical methods fail to effectively capture:

- Seasonal trends
- Demand fluctuations
- Promotional effects
- Sales volatility
- Long-term temporal dependencies
- Dynamic supply chain behavior

DemandCast AI solves these limitations using advanced AI forecasting techniques capable of learning complex demand patterns from historical sales data.

---

# Objectives

- Build an AI-powered multi-horizon demand forecasting system
- Improve forecasting accuracy using Machine Learning and Deep Learning
- Implement explainable forecasting using SHAP
- Detect forecasting drift and monitor model performance
- Automate retraining when model performance degrades
- Develop production-ready APIs using FastAPI
- Create an interactive forecasting dashboard using Streamlit
- Containerize the system using Docker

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

# Project Architecture

DemandCast_AI/
│
├── backend/
│ ├── app.py
│ ├── routes/
│ ├── services/
│ └── utils/
│
├── data/
│ └── raw/
│
├── explainability/
│ └── shap_analysis.py
│
├── frontend/
│ └── dashboard.py
│
├── models/
│ ├── xgboost_model.py
│ ├── lstm_model.py
│ └── tft_model.py
│
├── monitoring/
│ ├── metrics.py
│ └── drift_detection.py
│
├── notebooks/
│ ├── eda.py
│ └── feature_engineering.py
│
├── processed/
│
├── retraining/
│ └── retrain_pipeline.py
│
├── saved_models/
│
├── docker/
│ └── Dockerfile
│
├── requirements.txt
├── README.md
└── .dockerignore

---

# Core Technologies Used

## Programming Language

- Python

## Machine Learning

- XGBoost
- Scikit-learn

## Deep Learning

- PyTorch
- LSTM
- Temporal Fusion Transformer (TFT)

## Explainable AI

- SHAP

## Backend

- FastAPI
- Uvicorn

## Frontend

- Streamlit
- Plotly

## Monitoring & Retraining

- Drift Detection
- Automated Retraining Pipeline

## Deployment

- Docker

---

# Key Features

## Advanced Forecasting Models

- XGBoost forecasting
- LSTM demand prediction
- Temporal Fusion Transformer forecasting

## Feature Engineering

- Lag features
- Rolling statistics
- Date-based features
- Demand trend analysis

## Explainable AI

- SHAP feature importance
- Forecast interpretation
- Model transparency

## Production Backend

- FastAPI forecasting APIs
- Interactive Swagger documentation
- Real-time prediction support

## Interactive Dashboard

- Enterprise-style Streamlit dashboard
- Forecast visualization
- KPI analytics
- Demand trend analysis

## Monitoring System

- Forecast accuracy tracking
- Drift detection
- Error analysis

## Automated Retraining

- Performance degradation detection
- Automatic model retraining
- Model persistence using Joblib

## Deployment Support

- Docker containerization
- Cloud deployment ready

---

# Exploratory Data Analysis

The project performs extensive exploratory data analysis including:

- Sales trend visualization
- Missing value analysis
- Demand distribution analysis
- Time-series inspection
- Seasonal demand analysis

---

# Feature Engineering

The following forecasting features were generated:

## Date Features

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

These features help forecasting models learn temporal demand behavior effectively.

---

# Machine Learning Model

## XGBoost Forecasting Model

XGBoost was used as the baseline Machine Learning forecasting model.

### Features:

- Fast training
- Strong forecasting baseline
- Feature importance analysis
- High forecasting performance

### Evaluation Metrics:

- MAE
- RMSE
- WMAPE

---

# Deep Learning Models

## LSTM Forecasting Model

LSTM networks were implemented for sequential time-series forecasting.

### Capabilities:

- Long-term dependency learning
- Sequential demand pattern recognition
- Time-series forecasting

---

## Temporal Fusion Transformer (TFT)

Temporal Fusion Transformer was implemented for advanced multi-horizon forecasting.

### Features:

- Attention mechanism
- Multi-horizon forecasting
- Temporal feature learning
- State-of-the-art forecasting architecture

---

# Explainable AI

SHAP analysis was implemented to explain model predictions.

### SHAP Features:

- Feature importance analysis
- Forecast interpretability
- Demand influence visualization

Generated Outputs:

- SHAP summary plots
- SHAP feature importance graphs

---

# FastAPI Backend

The project includes production-ready APIs using FastAPI.

## API Endpoints

### Home Endpoint

GET /

### Health Check

GET /health

### Model Information

GET /model-info

### Forecast Endpoint

POST /forecast

---

# Streamlit Dashboard

An enterprise-style interactive dashboard was developed using Streamlit.

Dashboard Features:

- Forecast generation
- Demand visualization
- KPI monitoring
- Inventory analytics
- Forecast trend charts
- Interactive forecasting interface

---

# Monitoring and Drift Detection

The system continuously monitors:

- Forecast accuracy
- WMAPE
- RMSE
- Drift thresholds
- Forecast instability

Drift detection mechanisms identify abnormal forecasting behavior automatically.

---

# Automated Retraining Pipeline

The retraining pipeline automatically:

- Detects model degradation
- Retrains forecasting models
- Saves updated models
- Maintains forecasting quality

Saved models are stored using:

- Joblib
- Pickle serialization

---

# Docker Deployment

The project supports containerized deployment using Docker.

Docker Features:

- Portable deployment
- Environment consistency
- Production-ready setup
- Cloud deployment support

---

# Results

The forecasting system successfully:

- Reduced forecasting error
- Improved demand prediction accuracy
- Learned seasonal demand patterns
- Generated explainable forecasts
- Automated monitoring and retraining

---

# Future Improvements

Future enhancements may include:

- Real-time streaming forecasts
- Multi-store forecasting
- Reinforcement Learning optimization
- Cloud deployment automation
- Graph Neural Networks for product relationships
- Live competitor price integration
- Forecast anomaly detection
- Multi-agent forecasting systems

---

# Installation

## Clone Repository

```bash
git clone https://github.com/your-username/DemandCast_AI.git
```
