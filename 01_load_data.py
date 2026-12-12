import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

df1 = pd.read_csv("data/Audible_Catlog.csv")
df2 = pd.read_csv("data/Audible_Catlog_Advanced_Features.csv")

print("===== DATASET 1 =====")
print("Shape (rows, columns):", df1.shape)
print("Columns:", df1.columns.tolist())
print(df1.head())
print(df1.info())

print("\n===== DATASET 2 =====")
print("Shape (rows, columns):", df2.shape)
print("Columns:", df2.columns.tolist())
print(df2.head())
print(df2.info())