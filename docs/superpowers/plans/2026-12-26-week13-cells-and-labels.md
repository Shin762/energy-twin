# week13 作業計画：写真を切り分け、正解を付ける

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **タスク1〜3は Claude、タスク4〜5はオーナーが行う。`cells.py` の答えとテストの答えを Claude が書いてはいけない（CLAUDE.md）。**

**Goal:** 4か所の航空写真を 32×32 ピクセルのマスに切り、自分で付けた正解と組にして取り出せるようにする。

**Architecture:** 写真の取得（`fetch_tiles.py`）、正解付け（`label_tool.py`）、切り分けと読み込み（`cells.py`）を分ける。3つは、写真のファイルと正解の CSV だけでつながる。

**Tech Stack:** Python 3.12、NumPy、OpenCV、matplotlib、pytest（すべて導入済み。追加なし）

**Spec:** [設計メモ](../specs/2026-12-26-building-classifier-design.md)

## Global Constraints
- 写真は 1か所 512×512 ピクセル、マスは 32×32 ピクセル、1か所 16行×16列＝256マス
- マスの順番は、左上から右へ、次に下の行へ（行 → 列の順）
- 正解：マスの半分以上が建物なら 1、それ以外は 0
- 写真のファイルはコミットしない（`.gitignore` の `*.png` で対象外）。正解の CSV はコミットする
- 出典を README に書く：「出典：国土地理院「地理院タイル（全国最新写真（シームレス））」（https://maps.gsi.go.jp/development/ichiran.html）を加工して作成」
- 公開リポジトリなので、個人の事情は書かない

## 写真の場所（案）
地理院地図で見て、建物と、駐車場・道路などの明るい地面が両方あることを確かめた。
ズーム18。`x`・`y` は左上のタイル番号で、そこから 2×2 枚をつなぐ。

| 名前 | 場所 | 用途 | x | y | 写っているもの |
|---|---|---|---|---|---|
| `tsukuba` | つくば駅の周辺 | 学習 | 233097 | 102865 | 大きい駐車場、白い屋根、空き地 |
| `tama_center` | 多摩センター駅の周辺 | 学習 | 232596 | 103276 | 線路、駅の屋根、広場、小さい建物 |
| `port_island` | 神戸ポートアイランド | 確認 | 229530 | 104127 | 団地、学校、グラウンド |
| `toyosu` | 豊洲市場の周辺 | 試験 | 232859 | 103258 | 白い屋根、明るい道路と駐車場、工事中の土地 |

試験用の `toyosu` は、白い屋根と明るい地面が並ぶので、「明るさだけでは見分けられない」を試すのに向いている。

## ファイル

| ファイル（`exercises/week13/`） | 役割 | 書く人 |
|---|---|---|
| `places.py` | 4か所の名前・用途・タイル番号 | Claude |
| `fetch_tiles.py` | タイルを取得し `data/<名前>.png` を作る | Claude |
| `label_tool.py` | クリックで正解を付け `labels/<名前>.csv` に保存 | Claude |
| `test_tools.py` | 上の3つのテスト | Claude |
| `cells.py` | 切り分け、正解の読み込み | オーナー（穴埋めの骨組みは Claude） |
| `test_cells.py` | `cells.py` のテスト | オーナー（穴埋めの骨組みは Claude） |
| `README.md` | 問題文、予定、写真の出典 | Claude |

正解の CSV の形：見出しは `row,col,label,unsure`。256行、行 → 列の順。`label` と `unsure` は 0 か 1。

## Review Focus
- 正解付けを途中でやめて、また開く → 前の続きから始まる（タスク2）
- まだ付けていないマスがある CSV → 0 とみなさず、エラーで知らせる（タスク4 Q3）
- 写真の大きさがマスで割り切れない → 黙って端を捨てず、エラーで知らせる（タスク4 Q1）
- 写真と CSV のマスの数が違う → エラーで知らせる（タスク4 Q4）
- タイルの取得に失敗した → 欠けた写真を保存せず、止まる（タスク1）

---

### タスク1：写真の取得（Claude）
**Interfaces（あとで使うもの）**
- `places.PLACES: dict[str, dict]`。キーは名前、値は `{"use": "train"|"valid"|"test", "x": int, "y": int}`
- `fetch_tiles.join_tiles(tiles: list[list[np.ndarray]]) -> np.ndarray`
- `fetch_tiles.fetch_place(name: str, out_dir: Path) -> Path`

- [x] `test_tools.py` にテストを書く（通信はしない。ダウンロードの部分を偽物に差し替える）
  - `test_join_tiles_order`：色の違う 256×256 のタイル4枚が、左上・右上・左下・右下の正しい位置に入り、形が `(512, 512, 3)`
  - `test_fetch_place_stops_on_error`：1枚でも失敗したら例外になり、PNG ができていない
  - `test_places_split`：`use` が train 2、valid 1、test 1
- [x] `pytest exercises/week13/test_tools.py` → 失敗することを確かめる
- [x] 実装する。URL は `https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/18/{x}/{y}.jpg`。すでに PNG がある場所は取得しない
- [x] テストが通ることを確かめる
- [x] **オーナーの OK をもらってから**実行し、16枚を取得する。4枚の写真を目で見て、上の表と合うか確かめる
- [x] コミット：`Add photo locations and tile fetcher for week 13`

### タスク2：正解付けの画面（Claude）
**Interfaces（使うもの）** タスク1の `data/<名前>.png`
**Interfaces（あとで使うもの）** `labels/<名前>.csv`（上の形）。まだ付けていないマスの `label` は空

操作：写真全体に 16×16 の線を引いて表示する。

| 操作 | 動き |
|---|---|
| 左クリック | 建物（1）と建物以外（0）を切り替える |
| 右クリック | 「迷った」の印を付ける・外す |
| `f` キー | まだ付けていないマスを、全部「建物以外」にする（最後に1回使う） |

建物のマスだけをクリックし、最後に `f` を押せばよいので、256回押さなくて済む。1回の操作ごとに保存する。

- [x] `test_tools.py` に、画面を使わない部分のテストを足す
  - `test_labels_round_trip`：保存して読み直すと、同じ内容に戻る（まだ付けていないマスも含む）
  - `test_click_to_cell`：写真の位置 `(x=33, y=0)` は `(row=0, col=1)`、`(x=511, y=511)` は `(15, 15)`、写真の外は `None`
  - `test_fill_rest_keeps_buildings`：`f` で、付けたマスは変わらず、残りだけ 0 になる
- [x] 失敗を確かめる → 実装する → 通ることを確かめる
- [x] 画面を開き、クリック・保存・開き直しができることを確かめる。試しに付けた CSV は消す
- [x] コミット：`Add click tool for labelling cells`

### タスク3：課題の準備（Claude）
**Interfaces（オーナーが書く関数）** すべて `cells.py`

| 小問 | 関数 | 返すもの |
|---|---|---|
| Q1 | `split_cells(img, cell=32)` | 形 `(マスの数, cell, cell, 3)` の配列。割り切れなければ `ValueError` |
| Q2 | `cell_position(index, cols)` | そのマスの `(row, col)` |
| Q3 | `load_labels(path)` | 0/1 の配列、長さ 256。空のマスがあれば `ValueError` |
| Q4 | `make_dataset(image_path, label_path, cell=32)` | `(cells, labels)`。数が違えば `ValueError` |

- [x] `cells.py`：各関数に、説明・手順・似た例・`____` の穴埋めを書く。week11 と同じ形にし、答えは書かない
- [x] `test_cells.py`：「準備 → 実行 → 確認」の骨組みだけを書く。確かめる条件はオーナーが決める。Q1 は穴埋め、Q2 からは `pytest.fail("自分で書く")`
- [x] `README.md`：小問の一覧、予定、つまずきやすい所、正解付けのやり方、写真の出典
- [x] `pytest exercises/week13` で、`test_tools.py` は通り、`test_cells.py` は失敗することを確かめる
- [x] コミット：`Add week 13 exercise: cells and labels`

### タスク4：切り分けと読み込み（オーナー）
- [ ] Q1 → Q2 → Q3 → Q4 の順に、テストの条件を決めて書く → 関数を書く → `pytest exercises/week13 -k q1` のように確かめる
- [ ] Claude がレビューする。Review Focus の3つ（割り切れない、空のマス、数が違う）を確かめるテストがなければ、質問で気づかせる
- [ ] コミット

### タスク5：正解付け（オーナー）
- [ ] 4か所に正解を付ける：`python exercises/week13/label_tool.py tsukuba` のように、1か所ずつ
- [ ] 1か所目の `tsukuba` は、翌日に見ないで付け直し、違ったマスの数を記録する（自分の判断のぶれを知るため）
- [ ] 場所ごとの、建物・建物以外・迷ったマスの数を README に書く。**`toyosu` は数だけ見て、AI やルールの調整には使わない**
- [ ] コミットし、W01 のログを書く

## 予定（1/4〜）

| 日 | やること |
|---|---|
| 月 | 「画像を AI に渡す形」の説明を Claude から聞く → Q1 |
| 平日② | Q2 → Q3 |
| 平日③ | Q4 → `tsukuba` の正解付け |
| 平日④ | `tsukuba` の付け直し → `tama_center` |
| 休日 | `port_island`・`toyosu` → 数をまとめる → ログ・コミット |

## できたと言える条件
- `pytest exercises/week13` が全部通る
- 4か所の CSV に、空のマスがない
- 学習用の2か所に、建物と建物以外が両方ある
