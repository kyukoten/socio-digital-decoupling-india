import os
import time
import pandas as pd
import requests

RESOURCE_ID = "ade6e644-91b8-4d27-97ba-e8c42c48f278"
BASE_URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
RECORDS_PER_MONTH = 2000
BATCH_SIZE = 1000
IMPORTANT_COLUMNS = ["lsa", "operator", "technology", "speed_kbps", "month", "year"]


def clean_trai_dataframe(df_raw):
    if df_raw.empty:
        return pd.DataFrame(columns=["lsa", "operator", "technology", "month", "year", "speed_mbps"])
    df_lean = df_raw[IMPORTANT_COLUMNS].copy()
    df_lean["speed_mbps"] = pd.to_numeric(df_lean["speed_kbps"], errors="coerce") / 1024.0
    return df_lean.drop(columns=["speed_kbps"])


def smart_harvest_2025(api_key, records_per_month=RECORDS_PER_MONTH, batch_size=BATCH_SIZE):
    master_records = []
    session = requests.Session()

    for month in range(1, 13):
        print(f"Sampling Month: {month}/2025")
        for offset in range(0, records_per_month, batch_size):
            params = {
                "api-key": api_key,
                "format": "json",
                "offset": offset,
                "limit": min(batch_size, records_per_month - offset),
                "filters[year]": "2025",
                "filters[month]": str(month),
            }
            try:
                response = session.get(BASE_URL, params=params, timeout=15)
                if response.status_code != 200:
                    print(f"Month {month} offset {offset} failed with HTTP {response.status_code}")
                    break
                payload = response.json()
                records = payload.get("records", [])
                if not records:
                    break
                master_records.extend(records)
                time.sleep(0.2)
            except (requests.RequestException, ValueError) as exc:
                print(f"Error fetching month {month} offset {offset}: {exc}")
                break
        print(f"Total records collected: {len(master_records)}")

    return pd.DataFrame(master_records)


def main():
    api_key = os.getenv("DATA_GOV_API_KEY")
    if not api_key:
        raise RuntimeError("Missing DATA_GOV_API_KEY environment variable.")

    df_raw = smart_harvest_2025(api_key)
    if df_raw.empty:
        raise RuntimeError("No records harvested from data.gov.in.")

    df_lean = clean_trai_dataframe(df_raw)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_path = os.path.join(project_root, "data", "TRAI_Lean_Data_2025.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_lean.to_csv(output_path, index=False)
    print(f"Saved {len(df_lean)} rows to {output_path}")


if __name__ == "__main__":
    main()
