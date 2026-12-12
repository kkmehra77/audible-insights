import re
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

df1 = pd.read_csv("data/Audible_Catlog.csv")
df2 = pd.read_csv("data/Audible_Catlog_Advanced_Features.csv")

for d in (df1, df2):
    d["Book Name"] = d["Book Name"].astype(str).str.strip()
    d["Author"] = d["Author"].astype(str).str.strip()
    d["key_name"] = d["Book Name"].str.lower()
    d["key_author"] = d["Author"].str.lower()

df1["Rating"] = df1["Rating"].replace(-1, np.nan)
df2["Rating"] = df2["Rating"].replace(-1, np.nan)
df2["Listening Time"] = df2["Listening Time"].replace("-1", np.nan)
df2["Ranks and Genre"] = df2["Ranks and Genre"].replace("-1", np.nan)

keys = ["key_name", "key_author"]
df1 = df1.drop_duplicates(subset=keys, keep="first")
df2 = df2.drop_duplicates(subset=keys, keep="first")
print("File1 after dedupe:", df1.shape, "| File2 after dedupe:", df2.shape)

df = pd.merge(df1, df2, on=keys, how="outer", suffixes=("_cat", "_adv"))
print("Merged shape:", df.shape)

df["Book Name"] = df["Book Name_adv"].fillna(df["Book Name_cat"])
df["Author"] = df["Author_adv"].fillna(df["Author_cat"])
df["Rating"] = df["Rating_adv"].fillna(df["Rating_cat"])
df["Number of Reviews"] = df["Number of Reviews_adv"].fillna(df["Number of Reviews_cat"])
df["Price"] = df["Price_adv"].fillna(df["Price_cat"])

def to_minutes(text):
    if pd.isna(text):
        return np.nan
    hours = re.search(r"(\d+)\s*hour", text)
    mins = re.search(r"(\d+)\s*min", text)
    h = int(hours.group(1)) if hours else 0
    m = int(mins.group(1)) if mins else 0
    return h * 60 + m

df["Listening Minutes"] = df["Listening Time"].apply(to_minutes)

def get_genres(text):
    if pd.isna(text):
        return ""
    genres = []

    for name in re.findall(r"#[\d,]+\s+in\s+(.+?)(?=,\s*#|$)", text):
        name = re.sub(r"\(.*?\)", "", name).strip()    # bracket wala hissa hatao
        if name and "Audible Audiobooks & Originals" not in name and name not in genres:
            genres.append(name)
    return " | ".join(genres)

df["Genres"] = df["Ranks and Genre"].apply(get_genres)
df["Main Genre"] = df["Genres"].apply(lambda g: g.split("|")[0].strip() if g else "Unknown")

junk = ["not a robot", "Oops", "Brought to you by", "Exclusively from Audible"]
for j in junk:
    df.loc[df["Description"].str.contains(j, case=False, na=False), "Description"] = np.nan
df["Description"] = df["Description"].str.strip()

df = df[["Book Name", "Author", "Rating", "Number of Reviews", "Price",
         "Description", "Listening Minutes", "Genres", "Main Genre"]]

print("\nMissing values (cleaning se pehle):")
print(df.isnull().sum())

df = df.dropna(subset=["Rating"])                    # bina rating wali books hatao
df["Number of Reviews"] = df["Number of Reviews"].fillna(0)
df["Description"] = df["Description"].fillna("")
# Listening Minutes ko khali (NaN) hi rehne do, galat number bharna theek nahi
df["Price"] = df["Price"].fillna(df["Price"].median())

print("\nFinal shape:", df.shape)
print(df.isnull().sum())
print(df.head())

df.to_csv("data/cleaned_audible.csv", index=False)
print("\nSaved: data/cleaned_audible.csv")