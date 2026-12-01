from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window

import pandas as pd
import pytest

from pandas_basics import daily_energy, energy_by_unit, load_operation_csv, save_power_plot

CSV_PATH = Path(__file__).parent / "data" / "operation_sample.csv"


@pytest.fixture
def df():
    # Q10-Q12 use this ready-made table, so they can be solved before Q9.
    return pd.read_csv(CSV_PATH, parse_dates=["timestamp"])


def test_q9_load_operation_csv():
    df = load_operation_csv(CSV_PATH)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["timestamp", "unit", "power_kw"]
    assert len(df) == 96  # 2 days x 24 h x 2 units
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_q10_energy_by_unit(df):
    result = energy_by_unit(df)
    assert isinstance(result, pd.Series)
    assert result["CGS1"] == 9600
    assert result["CGS2"] == 9000


def test_q11_daily_energy(df):
    result = daily_energy(df)
    assert isinstance(result, pd.Series)
    assert result[date(2026, 12, 1)] == 10800
    assert result[date(2026, 12, 2)] == 7800


def test_q12_save_power_plot(df, tmp_path):
    out = tmp_path / "power.png"
    save_power_plot(df, out)
    assert out.exists()
    assert out.stat().st_size > 0
