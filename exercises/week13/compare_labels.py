import pandas as pd
from cells import load_labels

first = load_labels("exercises/week13/labels/tsukuba.csv")
again = load_labels("exercises/week13/labels/tsukuba_again.csv")

print(len(first), len(again))
print((first != again).sum())   # 違うマスの数

table = pd.read_csv("exercises/week13/labels/tsukuba.csv")
sure = (table["unsure"] == 0).to_numpy()   # 迷っていないマスが True

print(sure.sum())
print(((first != again) & sure).sum())   # 迷ったマスを除いた、違うマスの数