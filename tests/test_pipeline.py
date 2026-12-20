import os
import sys
import pandas as pd
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.data_harvester import clean_trai_dataframe
from scripts.data_integration import integrate_datasets


def test_clean_trai_dataframe_converts_speed_and_drops_kbps():
    raw = pd.DataFrame(
        {
            "lsa": ["Delhi", "Bihar"],
            "operator": ["A", "B"],
            "technology": ["4G", "5G"],
            "speed_kbps": ["1024", "invalid"],
            "month": [1, 2],
            "year": [2025, 2025],
            "extra_col": ["ignore", "ignore"],
        }
    )
    cleaned = clean_trai_dataframe(raw)
    assert list(cleaned.columns) == ["lsa", "operator", "technology", "month", "year", "speed_mbps"]
    assert cleaned.loc[0, "speed_mbps"] == pytest.approx(1.0)
    assert pd.isna(cleaned.loc[1, "speed_mbps"])


def test_clean_trai_dataframe_empty():
    cleaned = clean_trai_dataframe(pd.DataFrame())
    assert cleaned.empty
    assert "speed_mbps" in cleaned.columns


def test_integrate_datasets_handles_mapping_whitespace_and_imputation():
    trai = pd.DataFrame(
        {
            "lsa": ["UP West", "UP West", "Delhi"],
            "speed_mbps": [10.0, 20.0, 30.0],
        }
    )
    students = pd.DataFrame(
        {
            "State": [" Uttarakhand ", "Unknown State", None],
            "Internet_Access": ["High", "Medium", "Poor"],
        }
    )
    merged = integrate_datasets(trai, students)

    assert len(merged) == 3
    assert merged.loc[0, "lsa"] == "UP West"
    assert merged.loc[0, "Avg_Regional_Speed_Mbps"] == pytest.approx(15.0)
    assert bool(merged.loc[0, "State_Imputed"]) is False
    assert merged.loc[0, "Subjective_Access_Score"] == 3
    assert merged.loc[0, "Infrastructure_Efficiency"] == pytest.approx(45.0)

    assert bool(merged.loc[1, "State_Imputed"]) is True
    assert bool(merged.loc[2, "State_Imputed"]) is True
    assert merged.loc[1, "Avg_Regional_Speed_Mbps"] == pytest.approx(22.5)
    assert merged.loc[2, "Subjective_Access_Score"] == 1


def test_integrated_csv_schema_if_present():
    csv_path = os.path.join(PROJECT_ROOT, "data", "Integrated_AI_Auditor_Data.csv")
    if not os.path.exists(csv_path):
        pytest.skip("Integrated CSV not present")
    df = pd.read_csv(csv_path)
    required = {
        "lsa",
        "Avg_Regional_Speed_Mbps",
        "Subjective_Access_Score",
        "Infrastructure_Efficiency",
        "Daily_Usage_Hours",
        "Impact_on_Grades",
        "Trust_in_AI_Tools",
    }
    assert required.issubset(set(df.columns))
    assert df["Avg_Regional_Speed_Mbps"].notna().all()