# Week 5–6: NumPy, pandas, matplotlib

計画の5〜6週目。新しく出てくるもの：NumPy（数字の配列をまとめて計算するライブラリ）、pandas（表のデータを扱うライブラリ）、matplotlib（グラフを描くライブラリ）

この2週間の目標は**「画像も運転データも、数字の配列にすぎない」という感覚をつかむこと**。Phase 3 の画像AI や Phase 4 の点群も、中身は全部 NumPy の配列。

## 準備
`.venv` に numpy / pandas / matplotlib を入れてある（`requirements.txt` に記載）。入っているか確かめるには：

```powershell
.venv\Scripts\Activate.ps1
python -c "import numpy, pandas, matplotlib; print('ok')"
```

## 課題
1. `numpy_basics.py` の Q1〜Q8 を解く → `pytest exercises/week05/test_numpy_basics.py` で `12 passed`
2. `pandas_basics.py` の Q9〜Q12 を解く → `pytest exercises/week05/test_pandas_basics.py` で `4 passed`
3. **画像の課題**：Q6〜Q8 で作った画像を `plt.imshow(img, cmap="gray")` で実際に表示して、配列と見た目が一致しているか目で確かめる。気づいたことをログに書く
4. **休日の課題**：Q12 のグラフを `out/power.png` に保存して開き、「CGS2 が2日目の午前に止まっている」ことがグラフから読み取れるか確かめる（`out/` と `*.png` は git に入らない設定になっている）

## おすすめの順番
| 日 | やること |
|---|---|
| 平日① | 配列の作り方・`dtype`・`shape` → Q1・Q2 |
| 平日② | スライス、`for` を使わない計算 → Q3・Q4・Q5 |
| 平日③ | 画像は2次元配列 → Q6・Q7・Q8 → 課題3 |
| 平日④ | pandas の DataFrame と groupby → Q9・Q10・Q11 |
| 休日 | matplotlib → Q12 → 課題4 → ログ・コミット |

## つまずきやすいところ（ヒントではなく注意書き）
- Q5：`reshape` のあとの形 `(日数, 24)` で、`axis=0` と `axis=1` のどちらが「1日ごと」になるか。小さい配列で print して確かめる
- Q7：`uint8` は 0〜255 しか入らない。範囲を超えた計算をすると、エラーにならずに**黙っておかしな値**になる
- 公式の入門：[NumPy Absolute Beginners](https://numpy.org/doc/stable/user/absolute_beginners.html)、[Kaggle Learn: Pandas](https://www.kaggle.com/learn/pandas)
