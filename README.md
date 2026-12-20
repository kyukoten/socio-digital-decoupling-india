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
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.9+** (3.11 recommended) and **pip**

### 1. Clone the Repository
```bash
git clone [https://github.com/kyukoten/socio-digital-decoupling-india.git](https://github.com/kyukoten/socio-digital-decoupling-india.git)
cd socio-digital-decoupling-india
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Dashboard
```bash
streamlit run app.py
```

### 4. Run ETL, Offline ML Analysis & Unit Tests
```bash
python scripts/data_integration.py
python scripts/ml_model_shap.py
python -m pytest -v
```

*(Note: The processed CSV datasets are already included in `data/`. To re-harvest fresh telecom records from `data.gov.in`, set your API key via `export DATA_GOV_API_KEY="your_key"` on Linux/macOS or `$env:DATA_GOV_API_KEY="your_key"` in Windows PowerShell, then run `python scripts/data_harvester.py`.)*

### 5. Run with Docker
```bash
docker build -t india-ai-auditor .
docker run -p 8501:8501 india-ai-auditor
```

---

## 🧠 Key Algorithms, EDA & Empirical Findings

### 1. Multimodal Data Fusion (ETL Architecture)
1. **The Human Layer (`Students.csv`):** Survey responses from 3,614 Indian college students detailing AI tool preferences, daily usage hours, primary device, trust in AI, and self-reported grade impact. *(Raw dataset available on [Kaggle](https://www.kaggle.com/datasets/rakeshkapilavai/ai-tool-usage-by-indian-college-students-2025)).*
2. **The Physical Layer (`TRAI_Lean_Data_2025.csv`):** ~24,000 telecom speed records across 12 months of 2025 pulled from `api.data.gov.in`.
3. **The Bridge (`Integrated_AI_Auditor_Data.csv`):** Maps normalized state names to 19 TRAI Telecom Circles, flags unmapped/missing states in `State_Imputed`, and computes `Infrastructure_Efficiency = Avg_Regional_Speed_Mbps * Subjective_Access_Score`.

**Exploratory Data Analysis (State Usage & Regional Speed vs. Trust)**
Across the 3,614 surveyed students, primary device counts are led by **Laptop (1,336)**, followed by **Tablet (1,192)** and **Mobile (1,086)**. Regional TRAI circle averages range widely—from **32.79 Mbps** (West Bengal) and **29.50 Mbps** (Bihar) down to under **7 Mbps** in lower-speed circles.

![State Tool Heatmap](assets/state_tool_heatmap.png)

![Trust vs Regional Speed](assets/trust_vs_speed.png)

### 2. Model Evaluation & Explainable AI (SHAP Feature Attribution)
A **Random Forest Regressor** (`n_estimators=100, max_depth=5`) was evaluated on an 80/20 holdout split:
- **Offline 7-feature model (`scripts/ml_model_shap.py`):** R² = `0.0318`, MAE = `1.9611`, RMSE = `2.3224`.
- **Interactive 3-feature simulator (`app.py`, `min_samples_leaf=10`):** Holdout R² = `0.013`.
- **Correlation check:** Regional speed vs. reported grade impact showed near-zero linear correlation (`r = -0.028`), while daily AI usage hours had the highest positive linear correlation (`r = +0.057`).

**TreeSHAP** quantifies each feature's directional contribution inside the fitted tree model (statistical attribution rather than causal proof), showing that raw regional speed alone does not predict self-reported grades strongly in this dataset.

![SHAP Feature Attribution](assets/shap_causal_inference.png)

### 3. Unsupervised Clustering (K-Means Segmentation)
Using the Elbow Method to select `k = 3`, **K-Means Clustering** segmented students across four standardized features (`Avg_Regional_Speed_Mbps`, `Daily_Usage_Hours`, `Trust_in_AI_Tools`, `Impact_on_Grades`) into deterministic speed-ordered clusters:
- **High-Speed Cluster:** Avg speed `28.97 Mbps`, usage `2.63 hrs/day`, trust `2.91`, mean grade impact `-0.12`.
- **Low-Speed Cluster (Heavy Usage):** Avg speed `13.13 Mbps`, usage `3.56 hrs/day`, trust `2.96`, mean grade impact `+0.44`.
- **Mid-Speed Cluster (Light Usage):** Avg speed `13.25 Mbps`, usage `1.46 hrs/day`, trust `3.11`, mean grade impact `-0.44`.

| Elbow Method (`k = 3`) | K-Means Cluster Scatter Plot |
| :---: | :---: |
| ![Elbow Method](assets/elbow_method.png) | ![Cluster Archetypes](assets/cluster_archetypes.png) |

---

## ⚠️ Known Data Limitations

- **Missing State Labels:** 1,614 of 3,614 survey rows (44.7%) lack a recorded state (1,616 rows imputed overall after mapping). These rows are explicitly tracked via `State_Imputed = True`, excluded from the regional map and circle charts, and imputed with the national circle mean during modeling.
- **State vs. LSA Granularity:** TRAI separates `Mumbai` from `Maharashtra` and `UP East` from `UP West`, whereas the survey only records state-level labels, yielding **19 mapped telecom circles**.
- **Association vs. Causation:** Feature importances and SHAP values explain model behavior and statistical association, not causal proof.
- **Survey Distribution & Model Scope:** Survey trust ratings (~18.5%–22.1% per level) and study years are nearly uniform across categories, limiting predictive signal (low R²). Because tree ensembles cannot extrapolate beyond training bounds, simulator sliders are constrained to the observed dataset range.

---

## 📝 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
