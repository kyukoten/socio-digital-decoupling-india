import os
import pandas as pd

STATE_TO_LSA_MAPPING = {
    "uttar pradesh": "UP West",
    "chhattisgarh": "Madhya Pradesh",
    "uttarakhand": "UP West",
    "delhi ncr": "Delhi",
    "punjab": "Punjab",
    "chandigarh": "Punjab",
    "puducherry": "Tamil Nadu",
    "rajasthan": "Rajasthan",
    "meghalaya": "North East",
    "jharkhand": "Bihar",
    "maharashtra": "Maharashtra",
    "tamil nadu": "Tamil Nadu",
    "manipur": "North East",
    "arunachal pradesh": "North East",
    "telangana": "Andhra Pradesh",
    "orissa": "Orissa",
    "bihar": "Bihar",
    "madhya pradesh": "Madhya Pradesh",
    "himachal pradesh": "Himachal Pradesh",
    "kerala": "Kerala",
    "gujarat": "Gujarat",
    "assam": "Assam",
    "jammu": "Jammu & Kashmir",
    "nagaland": "North East",
    "karnataka": "Karnataka",
    "haryana": "Haryana",
    "west bengal": "West Bengal",
    "andhra pradesh": "Andhra Pradesh",
    "goa": "Maharashtra",
    "tripura": "North East",
    "sikkim": "West Bengal",
    "mizoram": "North East",
    "andaman": "West Bengal",
}

ACCESS_SCORE_MAPPING = {"Poor": 1, "Medium": 2, "High": 3}


def integrate_datasets(df_trai, df_students):
    lsa_performance = (
        df_trai.groupby("lsa", as_index=False)["speed_mbps"]
        .mean()
        .rename(columns={"speed_mbps": "Avg_Regional_Speed_Mbps"})
    )

    students = df_students.copy()
    normalized_state = students["State"].astype("string").str.strip().str.lower()
    students["lsa"] = normalized_state.map(STATE_TO_LSA_MAPPING)

    final_df = students.merge(lsa_performance, on="lsa", how="left")
    final_df["State_Imputed"] = final_df["Avg_Regional_Speed_Mbps"].isna()

    national_avg = lsa_performance["Avg_Regional_Speed_Mbps"].mean()
    final_df["Avg_Regional_Speed_Mbps"] = final_df["Avg_Regional_Speed_Mbps"].fillna(national_avg)

    final_df["Subjective_Access_Score"] = (
        final_df["Internet_Access"].astype("string").str.strip().map(ACCESS_SCORE_MAPPING)
    )
    final_df["Infrastructure_Efficiency"] = (
        final_df["Avg_Regional_Speed_Mbps"] * final_df["Subjective_Access_Score"]
    )
    return final_df


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")

    df_trai = pd.read_csv(os.path.join(data_dir, "TRAI_Lean_Data_2025.csv"))
    df_students = pd.read_csv(os.path.join(data_dir, "Students.csv"))

    final_df = integrate_datasets(df_trai, df_students)
    output_path = os.path.join(data_dir, "Integrated_AI_Auditor_Data.csv")
    final_df.to_csv(output_path, index=False)

    imputed = int(final_df["State_Imputed"].sum())
    mapped_circles = int(final_df["lsa"].nunique(dropna=True))
    print(f"Saved integrated dataset {final_df.shape} to {output_path}")
    print(f"Mapped circles: {mapped_circles} | Imputed state rows: {imputed}")


if __name__ == "__main__":
    main()
