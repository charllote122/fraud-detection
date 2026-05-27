# 🔍 Fraud Detection System

A production-ready machine learning system for real-time credit card fraud detection with FastAPI backend and Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-red.svg)](https://streamlit.io/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5%2B-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## 🎯 Overview

This project implements a complete fraud detection pipeline for credit card transactions using Logistic Regression. It includes:

- **Data preprocessing & feature engineering**
- **Handling imbalanced datasets** (SMOTE + class weights)
- **Hyperparameter tuning** (GridSearchCV)
- **REST API** (FastAPI) for real-time predictions
- **Interactive dashboard** (Streamlit) for visualization
- **Batch processing** support for CSV files
- **Production-ready** deployment with Docker

## ✨ Features

### Core ML Pipeline
- ✅ Automatic outlier handling (winsorization)
- ✅ Missing value imputation
- ✅ Robust scaling (handles outliers well)
- ✅ Feature engineering (time-based, amount-based, PCA interactions)
- ✅ Dimensionality reduction (SelectKBest)
- ✅ Class imbalance handling (SMOTE)
- ✅ Hyperparameter optimization
- ✅ SHAP interpretability

### API Features
- ✅ RESTful API with FastAPI
- ✅ Real-time single transaction prediction
- ✅ Batch prediction (up to 1000 transactions)
- ✅ CSV file upload support
- ✅ Automatic API documentation (Swagger UI)
- ✅ Health checks & monitoring
- ✅ CORS enabled

### Dashboard Features
- ✅ Interactive transaction entry
- ✅ Real-time fraud probability gauge
- ✅ Risk level indicators (Low/Medium/High/Critical)
- ✅ Batch CSV upload & analysis
- ✅ Analytics dashboard with visualizations
- ✅ Prediction history tracking
- ✅ Export results to CSV

## 📁 Project Structure
fraud-detection/
├── data/
│ └── raw/
│ └── creditcard.csv # Dataset (download separately)
├── models/ # Trained models
│ ├── fraud_detection_production.pkl
│ └── model_metadata.json
├── src/
│ ├── train.py # Model training pipeline
│ ├── api.py # FastAPI backend
│ ├── streamlit_app.py # Streamlit dashboard
│ ├── config.py # Configuration
│ └── utils.py # Utility functions
├── reports/ # Generated reports
│ ├── feature_importance.csv
│ └── shap_summary_plot.png
├── tests/
│ └── test_api.py # API tests
├── requirements.txt # Dependencies
├── Dockerfile # Docker configuration
├── docker-compose.yml # Docker compose
├── .env.example # Environment variables template
└── README.md # This file


## 🛠 Prerequisites

- **Python 3.11+** (3.13 supported)
- **8GB RAM** minimum (16GB recommended)
- **2GB free disk space**
- **Internet connection** (for downloading dataset)

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/charllote122/fraud-detection.git
cd fraud-detection

Create Virtual Environment
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/Mac
python3 -m venv .venv
source .venv/bin/activate

Install Dependancies
pip install --upgrade pip
pip install -r requirements.txt