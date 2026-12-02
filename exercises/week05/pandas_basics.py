"""Week 5-6 (part 2): pandas and matplotlib with dummy operation data.

Fill in each part so that `pytest exercises/week05/test_pandas_basics.py` passes.
Write it yourself. Ask Claude for hints, not answers.

データ: data/operation_sample.csv（ダミーの運転データ。2日分 × 1時間ごと × 2台）
    timestamp,unit,power_kw
    2026-12-01 00:00,CGS1,0
    2026-12-01 00:00,CGS2,250
    ...
"""

import pandas as pd
import matplotlib.pyplot as plt


def load_operation_csv(path):
    """Q9. CSV を読み込んで DataFrame（表のデータ）を返す。

    - 列は timestamp, unit, power_kw の3つ
    - timestamp 列は文字列ではなく「日時」の型にしておく
    使うもの: pd.read_csv の parse_dates 引数、または pd.to_datetime
    """
    df = pd.read_csv(path, parse_dates=['timestamp'])
    return df


def energy_by_unit(df):
    """Q10. 機器ごとの合計発電量 [kWh] を Series（名前つきの1列のデータ）で返す。

    - 1行 = 1時間なので、power_kw をそのまま足せば kWh になる
    - index は unit の名前（"CGS1", "CGS2"）
    week03 の Q2 を辞書と for で書いたのと同じことを、pandas で1〜2行で書く。
    使うもの: groupby
    """
    energy_series = df.groupby('unit')['power_kw'].sum()
    return energy_series


def daily_energy(df):
    """Q11. 日ごとの合計発電量 [kWh]（全機器の合計）を Series で返す。

    - index は日付（datetime.date 型。例: date(2026, 12, 1)）
    使うもの: timestamp 列の .dt.date、groupby
    """
    daily_energy_series = df.groupby(df['timestamp'].dt.date)['power_kw'].sum()
    return daily_energy_series


def save_power_plot(df, out_path):
    """Q12. 機器ごとの出力 [kW] の推移を折れ線グラフにして、out_path に PNG で保存する。

    - 横軸: 時刻、縦軸: 出力 [kW]
    - 機器ごとに1本の線（CGS1 と CGS2 で2本）。凡例（どの線がどれか）をつける
    - 軸ラベルとタイトルもつける
    テストはファイルができたかだけを見る。グラフの中身は自分で開いて確かめること。
    使うもの: matplotlib.pyplot（plt.plot, plt.legend, plt.xlabel, plt.savefig）
    """
    for unit, group in df.groupby('unit'):
        plt.step(x=group['timestamp'], y=group['power_kw'], where='post', label=unit)
    plt.legend()
    plt.xticks(rotation=45)
    plt.xlabel('Timestamp')
    plt.ylabel('Power (kW)')
    plt.title('Power Output by Unit')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
