import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="India AI Education Auditor", layout="wide")
st.title("Socio-Digital Decoupling: AI Education Auditor")
st.caption("Explore how regional 5G/4G speeds relate to student outcomes with Generative AI in India.")

LSA_COORDS = {
    "Delhi": {"lat": 28.7041, "lon": 77.1025},
    "Maharashtra": {"lat": 19.7515, "lon": 75.7139},
    "UP West": {"lat": 28.9845, "lon": 77.7064},
    "Madhya Pradesh": {"lat": 22.9734, "lon": 78.6569},
    "Punjab": {"lat": 31.1471, "lon": 75.3412},
    "Tamil Nadu": {"lat": 11.1271, "lon": 78.6569},
    "Rajasthan": {"lat": 27.0238, "lon": 74.2179},
    "North East": {"lat": 25.5788, "lon": 91.8933},
    "Bihar": {"lat": 25.0961, "lon": 85.3131},
    "Andhra Pradesh": {"lat": 15.9129, "lon": 79.7400},
    "Orissa": {"lat": 20.9517, "lon": 85.0985},
    "Himachal Pradesh": {"lat": 31.1048, "lon": 77.1665},
    "Kerala": {"lat": 10.8505, "lon": 76.2711},
    "Gujarat": {"lat": 22.2587, "lon": 71.1924},
    "Assam": {"lat": 26.2006, "lon": 92.9376},
    "Jammu & Kashmir": {"lat": 33.7782, "lon": 76.5762},
    "Karnataka": {"lat": 15.3173, "lon": 75.7139},
    "Haryana": {"lat": 29.0588, "lon": 76.0856},
    "West Bengal": {"lat": 22.9868, "lon": 87.8550},
}

FEATURES = ["Daily_Usage_Hours", "Avg_Regional_Speed_Mbps", "Subjective_Access_Score"]


@st.cache_data
def load_integrated_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return pd.read_csv(os.path.join(base_dir, "data", "Integrated_AI_Auditor_Data.csv"))


@st.cache_data
def load_trai_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "data", "TRAI_Lean_Data_2025.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_resource
def train_and_evaluate(data):
    ml_df = data.dropna(subset=FEATURES + ["Impact_on_Grades"]).copy()
    X = ml_df[FEATURES]
    y = ml_df["Impact_on_Grades"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    eval_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=10,
        random_state=42,
    )
    eval_model.fit(X_train, y_train)
    preds = eval_model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(root_mean_squared_error(y_test, preds)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target_min": float(y.min()),
        "target_max": float(y.max()),
    }

    importance_df = pd.DataFrame(
        {"Feature": FEATURES, "Importance": eval_model.feature_importances_}
    ).sort_values("Importance", ascending=True)

    return eval_model, metrics, importance_df


df = load_integrated_data()
trai_df = load_trai_data()
model, metrics, importance_df = train_and_evaluate(df)

mapped_df = df.dropna(subset=["lsa"]).copy()
missing_state_count = int(df["lsa"].isna().sum())
circle_means = (
    mapped_df.groupby("lsa", as_index=False)["Avg_Regional_Speed_Mbps"]
    .mean()
    .sort_values("Avg_Regional_Speed_Mbps", ascending=False)
)

speed_min = float(np.floor(circle_means["Avg_Regional_Speed_Mbps"].min()))
speed_max = float(np.ceil(circle_means["Avg_Regional_Speed_Mbps"].max()))
speed_default = float(round(circle_means["Avg_Regional_Speed_Mbps"].median(), 1))

usage_min = float(np.floor(df["Daily_Usage_Hours"].min()))
usage_max = float(np.ceil(df["Daily_Usage_Hours"].max()))
usage_default = float(round(df["Daily_Usage_Hours"].median(), 1))

st.sidebar.header("What-If Simulator")
st.sidebar.write("Adjust inputs within the observed dataset range to inspect model predictions.")

sim_usage = st.sidebar.slider(
    "Daily AI Usage (Hours)",
    min_value=usage_min,
    max_value=usage_max,
    value=min(max(usage_default, usage_min), usage_max),
    step=0.1,
)
sim_access = st.sidebar.selectbox(
    "Self-Reported Access Quality",
    options=[1, 2, 3],
    index=1,
    format_func=lambda x: {1: "1 - Poor", 2: "2 - Medium", 3: "3 - High"}[x],
)
sim_speed = st.sidebar.slider(
    "Regional Avg Speed (Mbps)",
    min_value=speed_min,
    max_value=speed_max,
    value=min(max(speed_default, speed_min), speed_max),
    step=0.5,
    help="Bounded to observed TRAI circle averages because tree-based models cannot extrapolate beyond training data.",
)

input_data = pd.DataFrame(
    {
        "Daily_Usage_Hours": [sim_usage],
        "Avg_Regional_Speed_Mbps": [sim_speed],
        "Subjective_Access_Score": [sim_access],
    }
)
predicted_impact = float(model.predict(input_data)[0])

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Surveyed Students", f"{len(df):,}")
kpi2.metric("Mapped Telecom Circles", f"{circle_means['lsa'].nunique()}")
kpi3.metric("Avg Circle Speed", f"{circle_means['Avg_Regional_Speed_Mbps'].mean():.2f} Mbps")
kpi4.metric("Model Holdout R2", f"{metrics['r2']:.3f}")

tab_sim, tab_map, tab_demo, tab_model = st.tabs(
    ["Overview & Simulator", "Infrastructure Map", "Student Usage", "Model & Limitations"]
)

with tab_sim:
    col1, col2 = st.columns([1.15, 1])

    with col1:
        st.subheader("Predicted Academic Impact")
        label = f"{predicted_impact:+.2f} points (target range: {metrics['target_min']:.0f} to {metrics['target_max']:.0f})"
        if predicted_impact > 0:
            st.success(f"**{label}**\n\nPositive predicted association for this input profile.")
        elif predicted_impact < 0:
            st.error(f"**{label}**\n\nNegative predicted association for this input profile.")
        else:
            st.info(f"**{label}**\n\nNeutral predicted association for this input profile.")
        st.caption(
            "Predictions reflect statistical patterns from the historical dataset and do not prove causal impact."
        )

    with col2:
        st.subheader("Top 5 Fastest Circles (TRAI Mean)")
        top_df = circle_means.head(5).rename(
            columns={"lsa": "Telecom Circle", "Avg_Regional_Speed_Mbps": "Mean Speed (Mbps)"}
        )
        top_df["Mean Speed (Mbps)"] = top_df["Mean Speed (Mbps)"].round(2)
        st.dataframe(top_df, hide_index=True, use_container_width=True)

    st.subheader("Regional Speed Baseline (TRAI Data)")
    if trai_df is not None and {"lsa", "speed_mbps"}.issubset(trai_df.columns):
        trai_filtered = trai_df[trai_df["lsa"].isin(circle_means["lsa"])].dropna(subset=["speed_mbps"])
        view_mode = st.radio(
            "Chart view",
            ["Raw Distribution (Boxplot)", "Circle Averages (Bar Chart)"],
            horizontal=True,
        )
        if view_mode == "Raw Distribution (Boxplot)":
            sorted_lsas = (
                trai_filtered.groupby("lsa")["speed_mbps"]
                .median()
                .sort_values(ascending=False)
                .index.tolist()
            )
            fig_base = px.box(
                trai_filtered,
                x="lsa",
                y="speed_mbps",
                category_orders={"lsa": sorted_lsas},
                points="outliers",
                template="plotly_dark",
                labels={"lsa": "Telecom Circle (LSA)", "speed_mbps": "Speed (Mbps)"},
                title="Speed Spread Across Operators, Technologies, and Months",
            )
        else:
            fig_base = px.bar(
                circle_means,
                x="lsa",
                y="Avg_Regional_Speed_Mbps",
                color="Avg_Regional_Speed_Mbps",
                color_continuous_scale="Plasma",
                template="plotly_dark",
                labels={"lsa": "Telecom Circle (LSA)", "Avg_Regional_Speed_Mbps": "Mean Speed (Mbps)"},
                title="Mean Download Speed by Telecom Circle (Mbps)",
            )
    else:
        fig_base = px.bar(
            circle_means,
            x="lsa",
            y="Avg_Regional_Speed_Mbps",
            color="Avg_Regional_Speed_Mbps",
            color_continuous_scale="Plasma",
            template="plotly_dark",
            labels={"lsa": "Telecom Circle (LSA)", "Avg_Regional_Speed_Mbps": "Mean Speed (Mbps)"},
            title="Mean Download Speed by Telecom Circle (Mbps)",
        )
    fig_base.update_layout(xaxis_tickangle=-40, margin={"r": 20, "t": 50, "l": 20, "b": 40})
    st.plotly_chart(fig_base, use_container_width=True)

with tab_map:
    st.subheader("National Telecom Circle Map")
    st.write("Bubble color shows mean speed (Mbps) and bubble size reflects surveyed student count per mapped circle.")

    dark_tiles = st.toggle("Use dark map style", value=True)
    chosen_style = "carto-darkmatter" if dark_tiles else "carto-positron"

    map_df = (
        mapped_df.groupby("lsa", as_index=False)
        .agg(
            Avg_Regional_Speed_Mbps=("Avg_Regional_Speed_Mbps", "mean"),
            Impact_on_Grades=("Impact_on_Grades", "mean"),
            Trust_in_AI_Tools=("Trust_in_AI_Tools", "mean"),
            Student_Count=("lsa", "count"),
        )
    )
    map_df["lat"] = map_df["lsa"].map(lambda x: LSA_COORDS.get(x, {}).get("lat"))
    map_df["lon"] = map_df["lsa"].map(lambda x: LSA_COORDS.get(x, {}).get("lon"))
    map_df = map_df.dropna(subset=["lat", "lon"])

    fig_map = px.scatter_map(
        map_df,
        lat="lat",
        lon="lon",
        hover_name="lsa",
        hover_data={
            "Avg_Regional_Speed_Mbps": ":.2f",
            "Impact_on_Grades": ":.2f",
            "Trust_in_AI_Tools": ":.2f",
            "Student_Count": True,
            "lat": False,
            "lon": False,
        },
        color="Avg_Regional_Speed_Mbps",
        size="Student_Count",
        color_continuous_scale=px.colors.sequential.Plasma,
        size_max=22,
        opacity=0.82,
        zoom=4.2,
        center={"lat": 22.5, "lon": 79.0},
        map_style=chosen_style,
        title="19 Mapped Telecom Circles by Mean Speed and Survey Volume",
    )
    fig_map.update_layout(
        height=540,
        margin={"r": 0, "t": 45, "l": 0, "b": 0},
        template="plotly_dark" if dark_tiles else "plotly_white",
        map_bounds={"west": 64, "east": 100, "south": 5, "north": 38},
    )
    st.plotly_chart(fig_map, use_container_width=True)

with tab_demo:
    col3, col4 = st.columns(2)

    with col3:
        usage_agg = (
            df.groupby(["Preferred_AI_Tool", "Device_Used"], as_index=False)["Daily_Usage_Hours"]
            .sum()
        )
        fig_usage = px.bar(
            usage_agg,
            x="Preferred_AI_Tool",
            y="Daily_Usage_Hours",
            color="Device_Used",
            barmode="stack",
            template="plotly_dark",
            labels={"Preferred_AI_Tool": "AI Tool", "Daily_Usage_Hours": "Total Daily Hours"},
            title="Total Daily AI Usage Hours by Tool and Device",
        )
        st.plotly_chart(fig_usage, use_container_width=True)

    with col4:
        trust_counts = (
            df["Trust_in_AI_Tools"]
            .value_counts()
            .sort_index()
            .rename_axis("Trust_Rating")
            .reset_index(name="Students")
        )
        trust_counts["Trust_Rating"] = trust_counts["Trust_Rating"].astype(str)
        fig_trust = px.pie(
            trust_counts,
            names="Trust_Rating",
            values="Students",
            hole=0.42,
            template="plotly_dark",
            title="Distribution of Student Trust in AI (1 = Low, 5 = High)",
        )
        st.plotly_chart(fig_trust, use_container_width=True)

    device_counts = (
        df["Device_Used"]
        .value_counts()
        .rename_axis("Device")
        .reset_index(name="Students")
    )
    fig_dev = px.bar(
        device_counts,
        x="Device",
        y="Students",
        text="Students",
        template="plotly_dark",
        title="Survey Respondent Count by Primary Device",
    )
    fig_dev.update_traces(textposition="outside")
    st.plotly_chart(fig_dev, use_container_width=True)

with tab_model:
    st.subheader("Holdout Evaluation (80/20 Split)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R2 Score", f"{metrics['r2']:.3f}")
    m2.metric("MAE", f"{metrics['mae']:.3f}")
    m3.metric("RMSE", f"{metrics['rmse']:.3f}")
    m4.metric("Test Samples", f"{metrics['test_rows']:,}")

    c_left, c_right = st.columns(2)
    with c_left:
        fig_imp = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            template="plotly_dark",
            title="Random Forest Feature Importances",
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with c_right:
        corr_cols = [
            "Avg_Regional_Speed_Mbps",
            "Daily_Usage_Hours",
            "Trust_in_AI_Tools",
            "Impact_on_Grades",
            "Subjective_Access_Score",
        ]
        avail_cols = [c for c in corr_cols if c in df.columns]
        corr_matrix = df[avail_cols].corr().round(3)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=True,
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            template="plotly_dark",
            title="Pearson Correlation Matrix",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("Known Data Limitations")
    st.markdown(
        f"- **Missing states:** {missing_state_count:,} of {len(df):,} survey rows ({(missing_state_count / len(df)) * 100:.1f}%) lack a state label and are excluded from the map/circle baseline while imputed with the national mean during modeling.\n"
        "- **Circle granularity:** TRAI splits `Mumbai` from `Maharashtra` and `UP East` from `UP West`, whereas the survey records state-level labels only, leaving 19 mapped circles.\n"
        "- **Association vs. causation:** Feature importances and SHAP values describe model attributions, not causal proof.\n"
        "- **Synthetic survey distribution:** Survey trust ratings and study years appear nearly uniform, which can limit predictive signal ($R^2$)."
    )
