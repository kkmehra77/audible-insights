import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


EXTRA_STOP_WORDS = {
    "audible", "audiobook", "audiobooks", "edition", "penguin", "presents", "notice",
    "conditions", "use", "payment", "terms", "amazon", "privacy", "recurring",
    "completing", "purchase", "book", "books", "series", "new", "york", "times",
    "best", "seller", "bestselling", "brought", "originals", "hindi", "nd", "th",
}
STOP_WORDS = list(ENGLISH_STOP_WORDS.union(EXTRA_STOP_WORDS))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)      # numbers aur symbols hatao
    text = re.sub(r"\s+", " ", text).strip()   # extra space hatao
    return text