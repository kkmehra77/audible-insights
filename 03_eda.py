import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # graph ko window me kholne ki jagah file me save karo
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
os.makedirs("charts", exist_ok=True)

df = pd.read_csv("data/cleaned_audible.csv")
df["Genres"] = df["Genres"].fillna("")
df["Description"] = df["Description"].fillna("")
print("Shape:", df.shape)
print(df.describe())

plt.figure(figsize=(8, 5))
sns.histplot(df["Rating"], bins=20, kde=True, color="steelblue")
plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Books ki sankhya")
plt.tight_layout()
plt.savefig("charts/01_rating_distribution.png")
plt.close()
print("\nAverage rating:", round(df["Rating"].mean(), 2))

genre_series = (df.loc[df["Genres"] != "", "Genres"]
                  .str.split("|").explode().str.strip())
top_genres = genre_series.value_counts().head(15)
print("\nTop 15 genres:\n", top_genres)

plt.figure(figsize=(9, 6))
sns.barplot(x=top_genres.values, y=top_genres.index, color="teal")
plt.title("Top 15 Popular Genres")
plt.xlabel("Books ki sankhya")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig("charts/02_top_genres.png")
plt.close()

top_authors = df["Author"].value_counts().head(10)
print("\nTop 10 authors (book count):\n", top_authors)

plt.figure(figsize=(9, 5))
sns.barplot(x=top_authors.values, y=top_authors.index, color="darkorange")
plt.title("Top 10 Authors (kitni books)")
plt.xlabel("Books ki sankhya")
plt.ylabel("Author")
plt.tight_layout()
plt.savefig("charts/03_top_authors.png")
plt.close()

author_stats = (df.groupby("Author")
                  .agg(avg_rating=("Rating", "mean"), books=("Book Name", "count"))
                  .query("books >= 3")
                  .sort_values("avg_rating", ascending=False)
                  .head(10))
print("\nHighest-rated authors (min 3 books):\n", author_stats)

top_books = (df[df["Number of Reviews"] >= 100]
             .sort_values(["Rating", "Number of Reviews"], ascending=False)
             [["Book Name", "Author", "Rating", "Number of Reviews"]]
             .head(10))
print("\nTop-rated books:\n", top_books)

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Number of Reviews", y="Rating", alpha=0.4)
plt.xscale("log")              # reviews ka range bahut bada hai, isliye log scale
plt.title("Rating vs Number of Reviews (log scale)")
plt.tight_layout()
plt.savefig("charts/04_rating_vs_reviews.png")
plt.close()

df["Review Group"] = pd.cut(df["Number of Reviews"],
                            bins=[-1, 0, 10, 100, 1000, 10**7],
                            labels=["0", "1-10", "11-100", "101-1000", "1000+"])
group_rating = df.groupby("Review Group", observed=True)["Rating"].agg(["mean", "count"])
print("\nReviews group ke hisaab se rating:\n", group_rating)

plt.figure(figsize=(8, 5))
sns.barplot(x=group_rating.index.astype(str), y=group_rating["mean"], color="slateblue")
plt.ylim(3, 5)
plt.title("Average Rating by Review Count Group")
plt.xlabel("Reviews ka group")
plt.ylabel("Average Rating")
plt.tight_layout()
plt.savefig("charts/05_rating_by_review_group.png")
plt.close()

corr = df[["Rating", "Number of Reviews", "Price", "Listening Minutes"]].corr()
print("\nCorrelation:\n", corr)

plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("charts/06_correlation_heatmap.png")
plt.close()

gems = df[(df["Rating"] >= 4.5) &
          (df["Number of Reviews"] >= 10) &
          (df["Number of Reviews"] <= 100)]
gems = gems.sort_values(["Rating", "Number of Reviews"], ascending=False)
print("\nHidden gems ki sankhya:", len(gems))
print(gems[["Book Name", "Author", "Rating", "Number of Reviews"]].head(10))

author_pop = df.groupby("Author").agg(total_reviews=("Number of Reviews", "sum"),
                                      avg_rating=("Rating", "mean"))
print("\nAuthor popularity vs rating correlation:",
      round(author_pop["total_reviews"].corr(author_pop["avg_rating"]), 3))

print("\nSaare graphs 'charts' folder me save ho gaye.")