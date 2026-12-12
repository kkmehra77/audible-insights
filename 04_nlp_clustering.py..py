import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from utils import clean_text, STOP_WORDS

df = pd.read_csv("data/cleaned_audible.csv")
for col in ["Description", "Genres"]:
    df[col] = df[col].fillna("")
df = df.reset_index(drop=True)

df["text_basic"] = (df["Book Name"] + " " + df["Author"] + " " + df["Description"]).apply(clean_text)
df["text_full"] = (df["Book Name"] + " " + df["Author"] + " " + df["Description"] + " " + df["Genres"]).apply(clean_text)

tfidf = TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=2, max_features=8000)
X = tfidf.fit_transform(df["text_full"])
print("TF-IDF matrix shape:", X.shape)

svd = TruncatedSVD(n_components=100, random_state=42)
X_small = svd.fit_transform(X)
X_small = X_small / np.linalg.norm(X_small, axis=1, keepdims=True).clip(min=1e-9)

print("\nK-Means ke liye best k dhundh rahe hain...")
best_k, best_score = None, -1
for k in [8, 12, 16, 20, 25]:
    km = KMeans(n_clusters=k, random_state=42, n_init=5)
    labels = km.fit_predict(X_small)
    score = silhouette_score(X_small, labels, sample_size=3000, random_state=42)
    print(f"k={k}  silhouette={score:.3f}")
    if score > best_score:
        best_k, best_score = k, score
print("Best k:", best_k)

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_small)

terms = np.array(tfidf.get_feature_names_out())
print("\n===== Clusters =====")
for c in range(best_k):
    idx = np.where(df["Cluster"] == c)[0]
    centroid = np.asarray(X[idx].mean(axis=0)).ravel()
    top_words = terms[centroid.argsort()[::-1][:8]]
    print(f"\nCluster {c} ({len(idx)} books)")
    print("  Top words:", ", ".join(top_words))
    print("  Examples :", " | ".join(df.loc[idx[:3], "Book Name"].str[:40]))
df.to_csv("data/clustered_audible.csv", index=False)
joblib.dump(tfidf, "data/tfidf.joblib")
joblib.dump(X_small, "data/x_small.joblib")
print("\nSaved: data/clustered_audible.csv, tfidf.joblib, x_small.joblib")