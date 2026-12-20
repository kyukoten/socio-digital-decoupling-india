import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES = [
    "Avg_Regional_Speed_Mbps",
    "Daily_Usage_Hours",
    "Trust_in_AI_Tools",
    "Impact_on_Grades",
]

MODEL_FEATURES = [
    "Year_of_Study",
    "Daily_Usage_Hours",
    "Trust_in_AI_Tools",
    "Awareness_Level",
    "Avg_Regional_Speed_Mbps",
    "Subjective_Access_Score",
    "Infrastructure_Efficiency",
]


def assign_speed_ordered_labels(kmeans_model, raw_labels):
    order = np.argsort(kmeans_model.cluster_centers_[:, 0])
    names = ["Low-Speed Cluster", "Mid-Speed Cluster", "High-Speed Cluster"]
    mapping = {int(cluster_id): names[rank] for rank, cluster_id in enumerate(order)}
    return pd.Series(raw_labels).map(mapping).values


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, "data", "Integrated_AI_Auditor_Data.csv")
    assets_dir = os.path.join(project_root, "assets")
    os.makedirs(assets_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    sns.set_theme(style="whitegrid")

    corr_cols = ["Avg_Regional_Speed_Mbps", "Trust_in_AI_Tools", "Impact_on_Grades", "Daily_Usage_Hours"]
    print("Correlation Matrix:")
    print(df[corr_cols].corr().round(3))

    plt.figure(figsize=(12, 5))
    sns.boxplot(
        data=df,
        x="Trust_in_AI_Tools",
        y="Avg_Regional_Speed_Mbps",
        hue="Trust_in_AI_Tools",
        palette="viridis",
        legend=False,
    )
    plt.title("Regional Internet Speed vs. Student Trust in AI")
    plt.xlabel("Trust in AI Tools (1 to 5)")
    plt.ylabel("Avg Regional Speed (Mbps)")
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, "trust_vs_speed.png"), dpi=200)
    plt.close()

    df_cluster = df.dropna(subset=CLUSTER_FEATURES).copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_cluster[CLUSTER_FEATURES])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(X_scaled)
    df_cluster["Speed_Cluster"] = assign_speed_ordered_labels(kmeans, raw_labels)

    print("\nCluster Profiles (Mean Values):")
    print(df_cluster.groupby("Speed_Cluster")[CLUSTER_FEATURES].mean().round(2))

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=df_cluster,
        x="Avg_Regional_Speed_Mbps",
        y="Impact_on_Grades",
        hue="Speed_Cluster",
        palette="Set1",
        alpha=0.7,
        s=70,
    )
    plt.title("K-Means Clusters: Regional Speed vs. Reported Grade Impact")
    plt.xlabel("Avg Regional Speed (Mbps)")
    plt.ylabel("Impact on Grades")
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, "cluster_archetypes.png"), dpi=200)
    plt.close()

    ml_df = df.dropna(subset=MODEL_FEATURES + ["Impact_on_Grades"]).copy()
    X = ml_df[MODEL_FEATURES]
    y = ml_df["Impact_on_Grades"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_train, y_train)
    preds = rf_model.predict(X_test)

    print("\nRandom Forest Holdout Metrics (7-feature model):")
    print(f"R2:   {r2_score(y_test, preds):.4f}")
    print(f"MAE:  {mean_absolute_error(y_test, preds):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_test, preds):.4f}")

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP Feature Attribution Summary (Non-Causal)")
    plt.tight_layout()
    shap_path = os.path.join(assets_dir, "shap_causal_inference.png")
    plt.savefig(shap_path, bbox_inches="tight", dpi=200)
    plt.close()
    print(f"\nSaved SHAP plot to {shap_path}")


if __name__ == "__main__":
    main()
