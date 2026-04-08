import re
import math
import os

# ─── Part 1: Preprocessing ───────────────────────────────────────────────────

def load_stopwords(path="stopwords.txt"):
    with open(path, "r") as f:
        return set(line.strip() for line in f if line.strip())

def clean(text):
    # Remove website links first
    text = re.sub(r'https?://\S+', '', text)
    # Remove characters that are not word chars or whitespace
    text = re.sub(r'[^\w\s]', ' ', text)
    # Lowercase
    text = text.lower()
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text, stopwords):
    words = text.split()
    return ' '.join(w for w in words if w not in stopwords)

def stem(word):
    if word.endswith('ing') and len(word) > 3:
        return word[:-3]
    if word.endswith('ly') and len(word) > 2:
        return word[:-2]
    if word.endswith('ment') and len(word) > 4:
        return word[:-4]
    return word

def stem_text(text):
    return ' '.join(stem(w) for w in text.split())

def preprocess(doc_path, stopwords):
    with open(doc_path, "r") as f:
        text = f.read()
    text = clean(text)
    text = remove_stopwords(text, stopwords)
    text = stem_text(text)
    return text

# ─── Part 2: TF-IDF ──────────────────────────────────────────────────────────

def compute_tf(words):
    total = len(words)
    tf = {}
    for w in words:
        tf[w] = tf.get(w, 0) + 1
    return {w: count / total for w, count in tf.items()}

def compute_idf(all_words_per_doc, vocab):
    N = len(all_words_per_doc)
    idf = {}
    for term in vocab:
        df = sum(1 for words in all_words_per_doc if term in words)
        idf[term] = math.log(N / df) + 1
    return idf

def top5(tfidf_scores):
    items = sorted(tfidf_scores.items(), key=lambda x: (-x[1], x[0]))
    return items[:5]

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    stopwords = load_stopwords("stopwords.txt")

    with open("tfidf_docs.txt", "r") as f:
        doc_paths = [line.strip() for line in f if line.strip()]

    preprocessed_texts = []
    preproc_paths = []

    for doc_path in doc_paths:
        text = preprocess(doc_path, stopwords)
        preprocessed_texts.append(text)

        base = os.path.basename(doc_path)
        out_path = "preproc_" + base
        preproc_paths.append(out_path)
        with open(out_path, "w") as f:
            f.write(text)

    # Build vocab and word sets per doc
    all_words_lists = [t.split() for t in preprocessed_texts]
    all_word_sets = [set(words) for words in all_words_lists]
    vocab = set(w for words in all_words_lists for w in words)

    idf = compute_idf(all_word_sets, vocab)

    for i, (doc_path, words) in enumerate(zip(doc_paths, all_words_lists)):
        tf = compute_tf(words)
        tfidf = {w: round(tf[w] * idf[w], 2) for w in tf}
        top = top5(tfidf)

        base = os.path.basename(doc_path)
        out_path = "tfidf_" + base
        with open(out_path, "w") as f:
            f.write(str(top) + "\n")

if __name__ == "__main__":
    main()