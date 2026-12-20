# 🇮🇳 Socio-Digital Decoupling: AI Education Auditor

![Python](https://img.shields.io/badge/Python-3.11-blue)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?logo=streamlit&logoColor=white)](https://india-ai-auditor.streamlit.app/)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest%20%7C%20K--Means%20%7C%20SHAP-green)
![CI](https://github.com/kyukoten/socio-digital-decoupling-india/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end data engineering, machine learning, and interactive visualization pipeline investigating the **Socio-Digital Decoupling hypothesis**: *How does a student's academic outcome with Generative AI relate to both their usage habits and the physical quality of 5G/4G telecom infrastructure in their region?* By merging Indian student AI-usage survey data with live **TRAI telecom performance records** harvested from the Govt. of India Open Data API (`data.gov.in`), this project audits regional infrastructure disparities across India through a 4-tab dark-mode policy simulator and offline Explainable AI (XAI) analysis.

---

## 📊 The Policy Simulator Dashboard

**👉 [Try the Live Policy Simulator Here](https://india-ai-auditor.streamlit.app/)**

*An interactive 4-tab Streamlit and Plotly web application allowing users to run bounded what-if infrastructure simulations, inspect raw TRAI circle speed distributions, explore an interactive dark/light telecom map, review student usage demographics, and verify live model holdout metrics ($R^2$, MAE, RMSE).*

### Overview & What-If Simulator
![Dashboard Preview](assets/dashboard_preview.png)

### Interactive National Infrastructure Map (19 Mapped Telecom Circles)
![Geospatial Map](assets/geospatial_map.png)

### Student AI Usage Demographics
![Student Usage Tab](assets/student_usage_tab.png)

### Live Model Holdout Evaluation & Data Limitations
![Model and Limitations Tab](assets/model_limitations_tab.png)

---

## ✨ Features

- **4-Tab Dark-Mode Policy Simulator (`app.py`):** Bounded Random Forest what-if simulator (preventing out-of-range tree extrapolation), live KPI cards, toggleable raw TRAI boxplot vs. circle average bar chart, and live 80/20 holdout evaluation metrics ($R^2$, MAE, RMSE), feature importances, and Pearson correlation heatmap.
- **Live Govt. API Harvesting (`scripts/data_harvester.py`):** Automated paginated REST extraction from `api.data.gov.in` across all 12 months of 2025 (~24,000 telecom records) with request timeouts, HTTP status validation, rate-limit pauses, and `kbps` → `Mbps` normalization.
- **Geospatial Data Fusion & ETL (`scripts/data_integration.py`):** Normalizes survey state names to official Telecom LSA (Licensed Service Area) circles, flags missing/unmapped states via `State_Imputed`, and engineers an `Infrastructure_Efficiency` metric.
- **Bounded Interactive Map (`px.scatter_map`):** Interactive dark/light tile toggle (`carto-darkmatter` / `carto-positron`) restricted to Indian geographic bounds, coloring 19 mapped telecom circles by mean speed and sizing bubbles by respondent volume.
- **Explainable AI (`scripts/ml_model_shap.py`):** TreeSHAP feature attribution on a 7-feature Random Forest Regressor (`n_estimators=100, max_depth=5`) paired with holdout evaluation metrics.
- **Deterministic K-Means Clustering:** StandardScaler + K-Means (`k=3`) across 4 standardized features (`Avg_Regional_Speed_Mbps`, `Daily_Usage_Hours`, `Trust_in_AI_Tools`, `Impact_on_Grades`) with centroid-sorted cluster labels.
- **Testing, Containerization & CI:** Pytest unit test suite (`tests/test_pipeline.py`), GitHub Actions CI workflow (`.github/workflows/ci.yml`), and production `Dockerfile`.

---

## 🛠️ Technology Stack

### Data Engineering & Backend
- **Python 3.11** – Core ETL, modeling, and dashboard logic
- **Requests** – Paginated REST API harvesting from `data.gov.in`
- **Pandas & NumPy** – Data cleaning, merging, imputation tracking, and feature engineering

### Machine Learning & Explainability
- **Scikit-Learn** – Random Forest Regressor, K-Means Clustering, StandardScaler, train/test evaluation metrics
- **SHAP** – TreeExplainer feature-attribution analysis

### Frontend & Visualization
- **Streamlit** – Locked dark-theme 4-tab interactive web dashboard
- **Plotly Express** – Interactive `scatter_map`, boxplots, stacked bars, donut charts, and correlation heatmaps
- **Seaborn & Matplotlib** – Offline EDA, clustering, and SHAP summary plots

### Engineering & DevOps
- **Pytest** – Automated unit tests for ETL cleaning, mapping, and schema integrity
- **GitHub Actions** – Automated syntax checks and test runs on every push
- **Docker** – Containerized deployment image exposing port `8501`

---

## 📁 Project Structure

```text
socio-digital-decoupling-india/
|-- .devcontainer/
|   |-- devcontainer.json
|-- .github/
|   |-- workflows/
|       |-- ci.yml
|-- .streamlit/
|   |-- config.toml
|-- assets/
|   |-- dashboard_preview.png
|   |-- geospatial_map.png
|   |-- student_usage_tab.png
|   |-- model_limitations_tab.png
|   |-- device_bottleneck_eda.png
|   |-- state_report_card.png
|   |-- state_tool_heatmap.png
|   |-- shap_causal_inference.png
|   |-- elbow_method.png
|   |-- cluster_archetypes.png
|-- data/
|   |-- Students.csv
|   |-- TRAI_Lean_Data_2025.csv
|   |-- Integrated_AI_Auditor_Data.csv
|-- notebooks/
|   |-- EDA_and_Prototyping.ipynb
|-- scripts/
|   |-- data_harvester.py
|   |-- data_integration.py
|   |-- ml_model_shap.py
|-- tests/
|   |-- test_pipeline.py
|-- .dockerignore
|-- .gitignore
|-- app.py
|-- Dockerfile
|-- LICENSE
|-- README.md
|-- requirements.txt