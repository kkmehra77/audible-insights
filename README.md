Audible ki audiobooks ke data se bana book recommendation system, jisme data cleaning, EDA, NLP, clustering, 3 recommendation models aur Streamlit app hai.


| File | Kaam |
|---|---|
| `02_merge_clean.py` | Dono datasets merge aur clean karna |
| `03_eda.py` | EDA aur charts (`charts/` folder me save hote hain) |
| `04_nlp_clustering.py` | TF-IDF features aur K-Means clustering |
| `05_recommenders.py` | Content-based, Cluster-based, Hybrid models + evaluation |
| `app.py` | Streamlit app |
| `utils.py` | Text cleaning helper |

1. `pip install -r requirements.txt`
2. In order me chalao: `02_merge_clean.py`, `04_nlp_clustering.py`, `05_recommenders.py`
3. `streamlit run app.py`

- **Content-based:** TF-IDF text (title, author, description, genre) par cosine similarity
- **Cluster-based:** K-Means cluster ke andar sabse similar books
- **Hybrid:** 60% similarity + 20% same cluster + 10% rating + 10% popularity

- Dataset me publication year aur user-wise ratings nahi hain
- Kai books ka description/genre missing hai

[https://audible-insights-kkmehra77.streamlit.app/]