# 🇮🇳 Socio-Digital Decoupling: AI Education Auditor

![Python](https://img.shields.io/badge/Python-3.11-blue)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_App-FF4B4B?logo=streamlit&logoColor=white)](https://india-ai-auditor.streamlit.app/)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest%20%7C%20K--Means%20%7C%20SHAP-green)
![CI](https://github.com/kyukoten/socio-digital-decoupling-india/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end data engineering, machine learning, and interactive visualization pipeline investigating the **Socio-Digital Decoupling hypothesis**: *Is a student's success with Generative AI truly determined by their usage habits, or is it bottlenecked by the physical quality of 5G/4G telecom infrastructure in their region?* By fusing 3,614 Indian student survey responses with ~24,000 live **TRAI telecom speed records** harvested from the Govt. of India Open Data API (`data.gov.in`), this project audits regional connectivity across India and empirically tests—rather than assumes—how network speed relates to reported academic impact.

---

## 📊 The Policy Simulator Dashboard

**👉 [Try the Live Policy Simulator Here](https://india-ai-auditor.streamlit.app/)**

*An interactive 4-tab dark-mode Streamlit and Plotly web application allowing users to run bounded what-if simulations, inspect raw TRAI speed distributions across telecom circles, explore a national infrastructure map, review student AI usage demographics, and audit live model holdout metrics (R², MAE, RMSE).*

### 1. Overview & What-If Simulator
![Dashboard Preview](assets/dashboard_preview.png)

### 2. Regional Speed Baseline (TRAI Data)
| Speed Spread Across Operators, Technologies & Months | Mean Download Speed by Telecom Circle (Mbps) |
| :---: | :---: |
| ![Speed Distribution Boxplot](assets/speed_distribution_boxplot.png) | ![Mean Speed by Telecom Circle](assets/circle_mean_speeds.png) |

### 3. National Infrastructure Map (19 Mapped Telecom Circles)
![Geospatial Map](assets/geospatial_map.png)

### 4. Student AI Usage Demographics
| Total Daily AI Usage Hours by Tool & Device | Distribution of Student Trust in AI (1–5) |
| :---: | :---: |
| ![Usage by Tool and Device](assets/usage_by_tool_device.png) | ![Student Trust Distribution](assets/student_trust_distribution.png) |

### 5. Live Model Diagnostics & Correlation Audit
| Random Forest Feature Importances | Pearson Correlation Matrix |
| :---: | :---: |
| ![Random Forest Feature Importances](assets/rf_feature_importances.png) | ![Pearson Correlation Matrix](assets/pearson_correlation_matrix.png) |

---

## ✨ Features

- **4-Tab Dark-Mode Policy Simulator (`app.py`):** Bounded Random Forest what-if simulator (preventing out-of-range tree extrapolation), live KPI cards, toggleable raw TRAI boxplot vs. circle mean bar chart, and live 80/20 holdout evaluation metrics (R², MAE, RMSE).
- **Live Govt. API Harvesting (`scripts/data_harvester.py`):** Automated paginated REST extraction from `api.data.gov.in` across all 12 months of 2025 (~24,000 records) with request timeouts, HTTP status validation, rate-limit pauses, and `kbps` → `Mbps` conversion.
- **Geospatial Data Fusion & ETL (`scripts/data_integration.py`):** Bridges subjective state labels to official TRAI Telecom LSA (Licensed Service Area) circles, tracks missing/unmapped states via `State_Imputed`, and engineers an `Infrastructure_Efficiency` feature.
- **Interactive Bounded Map (`px.scatter_map`):** Built with Plotly's modern MapLibre engine featuring a dark/light tile toggle (`carto-darkmatter` / `carto-positron`), geographic bounds locked to India, color-encoded mean speeds, and bubble sizes proportional to surveyed student volume.
- **Explainable AI (`scripts/ml_model_shap.py`):** TreeSHAP feature attribution on a 7-feature Random Forest Regressor (`n_estimators=100, max_depth=5`) paired with holdout evaluation metrics.
- **Deterministic K-Means Clustering:** StandardScaler + K-Means (`k=3`) across four features with centroid-sorted speed cluster labels.
- **Testing, Containerization & CI:** Automated Pytest unit test suite (`tests/test_pipeline.py`), GitHub Actions CI workflow (`.github/workflows/ci.yml`), and production `Dockerfile`.

---

## 🛠️ Technology Stack

### Data Engineering & Backend
- **Python 3.11** – Core ETL, modeling, and dashboard logic
- **Requests** – Paginated REST API harvesting from `data.gov.in`
- **Pandas & NumPy** – Data cleaning, merging, imputation tracking, and feature engineering

### Machine Learning & Explainability
- **Scikit-Learn** – Random Forest Regressor, K-Means Clustering, StandardScaler, holdout evaluation metrics
- **SHAP** – TreeExplainer feature-attribution analysis

### Frontend & Visualization
- **Streamlit** – Locked dark-theme 4-tab interactive web dashboard
- **Plotly Express** – Interactive `scatter_map`, boxplots, stacked bars, donut charts, and correlation heatmaps
- **Seaborn & Matplotlib** – Offline EDA, clustering, and SHAP summary plots

### Engineering & DevOps
- **Pytest** – Automated unit tests for ETL cleaning, mapping, and schema integrity
- **GitHub Actions** – Automated syntax verification and test runs on every push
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
|   |-- speed_distribution_boxplot.png
|   |-- circle_mean_speeds.png
|   |-- usage_by_tool_device.png
|   |-- student_trust_distribution.png
|   |-- rf_feature_importances.png
|   |-- pearson_correlation_matrix.png
|   |-- state_tool_heatmap.png
|   |-- trust_vs_speed.png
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

Licensed under the MIT License — see the [LICENSE](LICENSE) file for details.