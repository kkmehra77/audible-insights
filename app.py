import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse

st.set_page_config(page_title="Audible Insights", page_icon="🎧", layout="wide")

SHOW = ["Book Name", "Author", "Rating", "Number of Reviews", "Price"]

@st.cache_data
def load_data():
    df = pd.read_csv("data/clustered_audible.csv")
    for col in ["Description", "Genres"]:
        df[col] = df[col].fillna("")
    X = sparse.load_npz("data/tfidf_matrix.npz")
    return df, X

df, X = load_data()

rating_norm = ((df["Rating"] - df["Rating"].min()) / (df["Rating"].max() - df["Rating"].min())).values
pop = np.log1p(df["Number of Reviews"].values)
pop_norm = pop / pop.max()
labels = (df["Book Name"].str[:70] + "  —  " + df["Author"]).tolist()

def similarity_row(i):
    """Book i ki baaki sab books se similarity."""
    return (X @ X[i].T).toarray().ravel()

def recommend(i, model, n):
    sim = similarity_row(i)
    same_cluster = (df["Cluster"].values == df.loc[i, "Cluster"])
    if model == "Content-based":
        scores = sim
    elif model == "Cluster-based":
        scores = np.where(same_cluster, sim, -1.0)
    else:
        scores = 0.6 * sim + 0.2 * same_cluster + 0.1 * rating_norm + 0.1 * pop_norm
    scores = scores.copy()
    scores[i] = -9                                   # book khud ko recommend na ho
    top = scores.argsort()[::-1][:n]
    out = df.loc[top, SHOW].copy()
    out.insert(0, "Match", (np.clip(sim[top], 0, 1) * 100).round(0).astype(int).astype(str) + "%")
    return out.reset_index(drop=True)

def weighted_rating(frame, m=100):
    C = df["Rating"].mean()
    v = frame["Number of Reviews"]
    return (v / (v + m)) * frame["Rating"] + (m / (v + m)) * C

@st.cache_data
def genre_list():
    g = df.loc[df["Genres"] != "", "Genres"].str.split("|").explode().str.strip()
    counts = g.value_counts()
    return counts[counts >= 10].index.tolist()

st.sidebar.title("🎧 Audible Insights")
page = st.sidebar.radio("Menu", ["📚 Book se recommend", "🎭 Genre se recommend",
                                 "💎 Hidden Gems", "📊 EDA & Charts"])
st.sidebar.caption(f"Dataset: {len(df)} books")

if page == "📚 Book se recommend":
    st.title("📚 Aapko jo book pasand hai, uske jaisi books")
    choice = st.selectbox("Apni pasandeeda book chuno (type karke search kar sakte ho)",
                          options=range(len(df)), format_func=lambda i: labels[i])
    col1, col2 = st.columns(2)
    model = col1.radio("Model", ["Content-based", "Cluster-based", "Hybrid"], horizontal=True)
    n = col2.slider("Kitni recommendations?", 3, 15, 5)

    book = df.loc[choice]
    st.subheader(book["Book Name"])
    st.write(f"✍️ {book['Author']}  |  ⭐ {book['Rating']}  |  💬 {int(book['Number of Reviews'])} reviews")
    if book["Description"]:
        st.caption(book["Description"][:400])

    if st.button("Recommend karo"):
        st.dataframe(recommend(choice, model, n))

elif page == "🎭 Genre se recommend":
    st.title("🎭 Pasandeeda genre ki top books")
    genre = st.selectbox("Genre chuno", genre_list())
    n = st.slider("Kitni books?", 3, 20, 5)
    sub = df[df["Genres"].str.contains(genre, regex=False)].copy()
    sub["Score"] = weighted_rating(sub).round(2)
    st.write(f"**{genre}** me {len(sub)} books mili.")
    st.dataframe(sub.sort_values("Score", ascending=False)[SHOW].head(n).reset_index(drop=True))

elif page == "💎 Hidden Gems":
    st.title("💎 Hidden Gems: achhi rating, kam popularity")
    min_rating = st.slider("Kam se kam rating", 4.0, 5.0, 4.5, 0.1)
    low, high = st.slider("Reviews ki range", 1, 500, (10, 100))
    gems = df[(df["Rating"] >= min_rating) & (df["Number of Reviews"].between(low, high))]
    st.write(f"{len(gems)} books mili.")
    st.dataframe(gems.sort_values(["Rating", "Number of Reviews"], ascending=False)[SHOW]
                 .head(30).reset_index(drop=True))
else:
    st.title("📊 Data ke Charts")
    sns.set_theme(style="whitegrid")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rating distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["Rating"], bins=20, kde=True, ax=ax, color="steelblue")
        st.pyplot(fig)
    with c2:
        st.subheader("Top 15 genres")
        g = (df.loc[df["Genres"] != "", "Genres"].str.split("|").explode().str.strip()
               .value_counts().head(15))
        fig, ax = plt.subplots()
        sns.barplot(x=g.values, y=g.index, ax=ax, color="teal")
        st.pyplot(fig)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Rating vs Reviews")
        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x="Number of Reviews", y="Rating", alpha=0.4, ax=ax)
        ax.set_xscale("log")
        st.pyplot(fig)
    with c4:
        st.subheader("Correlation heatmap")
        fig, ax = plt.subplots()
        sns.heatmap(df[["Rating", "Number of Reviews", "Price"]].corr(),
                    annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)

    st.subheader("Top 10 authors (kitni books)")
    st.bar_chart(df["Author"].value_counts().head(10))