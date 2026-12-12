import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import linear_kernel
from utils import STOP_WORDS

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 55)


df = pd.read_csv("data/clustered_audible.csv")
for col in ["Description", "Genres", "text_full", "text_basic"]:
    df[col] = df[col].fillna("")

tfidf = TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=2, max_features=8000)
X = tfidf.fit_transform(df["text_full"])
sparse.save_npz("data/tfidf_matrix.npz", X)          # Streamlit app me kaam aayega
sim = linear_kernel(X, X).astype("float32")           # har book ki har book se similarity (0 se 1)

rating_norm = ((df["Rating"] - df["Rating"].min()) / (df["Rating"].max() - df["Rating"].min())).values
pop = np.log1p(df["Number of Reviews"].values)
pop_norm = pop / pop.max()

SHOW = ["Book Name", "Author", "Rating", "Number of Reviews"]

def find_book(title):
    """Title ka kuch hissa likho, pehli matching book ka index mil jayega."""
    hits = df.index[df["Book Name"].str.lower().str.contains(title.lower(), regex=False)]
    if len(hits) == 0:
        raise ValueError(f"'{title}' naam ki koi book nahi mili")
    return hits[0]
def recommend_content(title, n=5):
    i = find_book(title)
    scores = sim[i].copy()
    scores[i] = -1                                    # book khud ko recommend na ho
    top = scores.argsort()[::-1][:n]
    return df.loc[top, SHOW]

def recommend_cluster(title, n=5):
    i = find_book(title)
    same = df.index[(df["Cluster"] == df.loc[i, "Cluster"]) & (df.index != i)]

    top = same[sim[i, same].argsort()[::-1][:n]]
    return df.loc[top, SHOW]

def hybrid_scores(i):
    same_cluster = (df["Cluster"].values == df.loc[i, "Cluster"]).astype(float)
    return 0.6 * sim[i] + 0.2 * same_cluster + 0.1 * rating_norm + 0.1 * pop_norm

def recommend_hybrid(title, n=5):
    i = find_book(title)
    scores = hybrid_scores(i)
    scores[i] = -1
    top = scores.argsort()[::-1][:n]
    return df.loc[top, SHOW]

def weighted_rating(frame, m=100):
    """Kam reviews wali book ki high rating par aankh band bharosa na karo."""
    C = df["Rating"].mean()
    v = frame["Number of Reviews"]
    return (v / (v + m)) * frame["Rating"] + (m / (v + m)) * C

def recommend_by_genre(genre, n=5):
    """Scenario 1: naya user, jise ek genre pasand hai (jaise Science Fiction)."""
    sub = df[df["Genres"].str.contains(genre, case=False, regex=False)].copy()
    sub["score"] = weighted_rating(sub)
    return sub.sort_values("score", ascending=False)[SHOW].head(n)

def recommend_for_user(liked_titles, n=5):
    """Scenario 2: user ne kuch books pasand ki hain, unke jaisi aur books do."""
    idx = [find_book(t) for t in liked_titles]
    scores = np.mean([hybrid_scores(i) for i in idx], axis=0)
    scores[idx] = -1
    top = scores.argsort()[::-1][:n]
    return df.loc[top, SHOW]

def hidden_gems(n=10):
    """Scenario 3: rating high, par reviews kam."""
    g = df[(df["Rating"] >= 4.5) & (df["Number of Reviews"].between(10, 100))]
    return g.sort_values(["Rating", "Number of Reviews"], ascending=False)[SHOW].head(n)

print("=== Content-based: 'Atomic Habits' jaisi books ===")
print(recommend_content("Atomic Habits"))
print("\n=== Cluster-based: 'Atomic Habits' jaisi books ===")
print(recommend_cluster("Atomic Habits"))
print("\n=== Hybrid: 'Atomic Habits' jaisi books ===")
print(recommend_hybrid("Atomic Habits"))

print("\n=== Scenario 1: Science Fiction pasand karne wale user ke liye Top 5 ===")
print(recommend_by_genre("Science Fiction"))

print("\n=== Scenario 2: jisne thrillers ko high rate kiya ===")
liked = (df[df["Genres"].str.contains("Thrillers", case=False) & (df["Rating"] >= 4.5)]
         .sort_values("Number of Reviews", ascending=False)["Book Name"].head(2).tolist())
print("User ki pasandeedaa books:", liked)
print(recommend_for_user(liked))

print("\n=== Scenario 3: Hidden gems ===")
print(hidden_gems())

K = 5
pool = df[df["Genres"] != ""].reset_index(drop=True)
genre_sets = pool["Genres"].apply(lambda g: set(x.strip() for x in g.split("|")))

def build_features(text_col):
    t = TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=2, max_features=8000)
    M = t.fit_transform(pool[text_col])
    S = linear_kernel(M, M)
    svd = TruncatedSVD(n_components=min(100, M.shape[1] - 1), random_state=42)
    Z = svd.fit_transform(M)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(min=1e-9)
    clusters = KMeans(n_clusters=20, random_state=42, n_init=5).fit_predict(Z)
    return S, clusters

def precision_recall(S, clusters, mode):
    prec, rec = [], []
    r_norm = ((pool["Rating"] - pool["Rating"].min()) / (pool["Rating"].max() - pool["Rating"].min())).values
    p = np.log1p(pool["Number of Reviews"].values); p = p / p.max()
    for i in range(len(pool)):
        if mode == "content":
            sc = S[i].copy()
        elif mode == "cluster":
            sc = np.where(clusters == clusters[i], S[i], -1.0)
        else:  # hybrid
            sc = 0.6 * S[i] + 0.2 * (clusters == clusters[i]) + 0.1 * r_norm + 0.1 * p
        sc[i] = -9
        top = sc.argsort()[::-1][:K]
        relevant_all = [j for j in range(len(pool)) if j != i and genre_sets[i] & genre_sets[j]]
        if not relevant_all:
            continue
        hits = sum(1 for j in top if genre_sets[i] & genre_sets[j])
        prec.append(hits / K)
        rec.append(hits / len(relevant_all))
    return np.mean(prec), np.mean(rec)

pool["title_only"] = pool["Book Name"].apply(lambda x: x.lower())
feature_sets = {"Sirf Title": "title_only", "Title+Author+Description": "text_basic"}

rows = []
for fname, col in feature_sets.items():
    S, clusters = build_features(col)
    for mode in ["content", "cluster", "hybrid"]:
        p, r = precision_recall(S, clusters, mode)
        rows.append({"Features": fname, "Model": mode, f"Precision@{K}": round(p, 3), f"Recall@{K}": round(r, 4)})

result = pd.DataFrame(rows)
print(f"\n=== Model comparison (Precision@{K}, Recall@{K}) ===")
print(result.to_string(index=False))

def rating_rmse(k=10):
    errs, base = [], []
    mean_rating = df["Rating"].mean()
    for i in range(len(df)):
        s = sim[i].copy(); s[i] = -1
        nn = s.argsort()[::-1][:k]
        w = s[nn].clip(min=0)
        pred = np.average(df["Rating"].values[nn], weights=w) if w.sum() > 0 else mean_rating
        errs.append((pred - df["Rating"].values[i]) ** 2)
        base.append((mean_rating - df["Rating"].values[i]) ** 2)
    return np.sqrt(np.mean(errs)), np.sqrt(np.mean(base))

rmse, base_rmse = rating_rmse()
print(f"\nRating prediction RMSE (similar books se): {rmse:.3f}")
print(f"Baseline RMSE (sabko average rating do):    {base_rmse:.3f}")