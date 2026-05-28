# ============================================
# FAKE REVIEW DETECTION - FINAL LOGISTIC MODEL
# ============================================

import pandas as pd
import string
import pickle
import matplotlib.pyplot as plt
import re
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scipy.sparse import hstack, csr_matrix

# =====================================
# STEP 1: LOAD DATASETS
# =====================================

file1 = "C:\\Users\\Nayan_pp3onak\\OneDrive\\Desktop\\mini project\\final_labeled_fake_reviews.csv"
file2 = "C:\\Users\\Nayan_pp3onak\\OneDrive\\Desktop\\mini project\\fake reviews dataset.csv"

data1 = pd.read_csv(file1)
data2 = pd.read_csv(file2)

# =====================================
# STEP 2: STANDARDIZE COLUMN NAMES
# =====================================

if "text" in data1.columns:
    data1.rename(columns={"text": "review"}, inplace=True)

if "text_" in data2.columns:
    data2.rename(columns={"text_": "review"}, inplace=True)

# =====================================
# STEP 3: FIX LABELS
# =====================================

data1["label"] = data1["label"].astype(str).str.lower()
data2["label"] = data2["label"].astype(str).str.lower()

data1["label"] = data1["label"].replace({
    "true": "genuine",
    "false": "fake",
    "0": "genuine",
    "1": "fake"
})

data2["label"] = data2["label"].replace({
    "cg": "fake",
    "or": "genuine"
})

# =====================================
# STEP 4: MERGE DATA
# =====================================

data = pd.concat([
    data1[["review", "label", "rating", "helpful_vote", "verified_purchase", "user_review_burst"]],
    data2[["review", "label"]]
], ignore_index=True)

data = data[data["label"].isin(["fake", "genuine"])]

data.dropna(subset=["review"], inplace=True)
data.drop_duplicates(subset=["review"], inplace=True)

print("\nFinal Label Distribution:")
print(data["label"].value_counts())

# =====================================
# STEP 5: CLEAN TEXT
# =====================================

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

data["clean_review"] = data["review"].apply(clean_text)

# =====================================
# STEP 6: WORD + CHAR TF-IDF
# =====================================

word_tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1,2),
    min_df=2,
    max_df=0.9
)

char_tfidf = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3,5),
    max_features=6000,
    min_df=2
)

X_word = word_tfidf.fit_transform(data["clean_review"])
X_char = char_tfidf.fit_transform(data["clean_review"])

X_text = hstack((X_word, X_char))

# =====================================
# STEP 7: EXTRA FEATURES + SCALING
# =====================================

data["rating"] = data.get("rating", 0)
data["helpful_vote"] = data.get("helpful_vote", 0)
data["verified_purchase"] = data.get("verified_purchase", 0)
data["user_review_burst"] = data.get("user_review_burst", 0)

data["verified_purchase"] = data["verified_purchase"].astype(str).map({
    "true": 1, "false": 0
}).fillna(0)

data["review_length"] = data["review"].apply(len)
data["exclamation_count"] = data["review"].apply(lambda x: x.count("!"))
data["uppercase_ratio"] = data["review"].apply(
    lambda x: sum(1 for c in x if c.isupper()) / (len(x)+1)
)
data["word_count"] = data["review"].apply(lambda x: len(x.split()))

extra = data[[
    "rating",
    "helpful_vote",
    "verified_purchase",
    "review_length",
    "exclamation_count",
    "uppercase_ratio",
    "word_count",
    "user_review_burst"
]].fillna(0)

# 🔥 SCALE FEATURES
scaler = StandardScaler()
extra_scaled = scaler.fit_transform(extra)
extra_sparse = csr_matrix(extra_scaled)

# Combine
X = hstack((X_text, extra_sparse))
y = data["label"]

# =====================================
# STEP 8: TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.09,
    stratify=y,
    random_state=42
)

# =====================================
# STEP 9: LOGISTIC REGRESSION (FIXED)
# =====================================

model = LogisticRegression(
    solver='liblinear',   # stable solver
    C=2,
    max_iter=3000,
    class_weight='balanced'
)

model.fit(X_train, y_train)

# =====================================
# STEP 10: EVALUATION
# =====================================

y_pred = model.predict(X_test)

print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =====================================
# STEP 11: SAVE MODEL
# =====================================

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(word_tfidf, open("word_vectorizer.pkl", "wb"))
pickle.dump(char_tfidf, open("char_vectorizer.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nModel Saved Successfully!")

# =====================================
# STEP 12: LIVE PREDICTION
# =====================================

def predict_live_reviews(review_list):

    fake_count = 0
    genuine_count = 0

    for review in review_list:
        review_clean = clean_text(review)

        word_vec = word_tfidf.transform([review_clean])
        char_vec = char_tfidf.transform([review_clean])
        text_vec = hstack((word_vec, char_vec))

        extra = pd.DataFrame([{
            "rating": 4,
            "helpful_vote": 1,
            "verified_purchase": 1,
            "review_length": len(review),
            "exclamation_count": review.count("!"),
            "uppercase_ratio": sum(1 for c in review if c.isupper()) / (len(review)+1),
            "word_count": len(review.split()),
            "user_review_burst": 0
        }])

        extra_scaled = scaler.transform(extra)
        final_input = hstack((text_vec, extra_scaled))

        prediction = model.predict(final_input)[0]

        if prediction == "fake":
            fake_count += 1
        else:
            genuine_count += 1

    total = len(review_list)

    print("\nLive Prediction Result:")
    print("Fake:", fake_count, f"({(fake_count/total)*100:.2f}%)")
    print("Genuine:", genuine_count, f"({(genuine_count/total)*100:.2f}%)")

# =====================================
# TEST
# =====================================

sample_reviews = [
    "The product quality is excellent and delivery was fast",
    "I am very satisfied with this purchase",
    "Completely fake product do not buy",
    "Worst experience ever waste of money"
]

predict_live_reviews(sample_reviews)