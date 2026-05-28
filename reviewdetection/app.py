from flask import Flask, render_template, request, redirect, url_for
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import pandas as pd
import time
import pickle
import string
import re
import os
from collections import Counter
from scipy.sparse import hstack

# ============================================
# INITIALIZE FLASK APP
# ============================================
app = Flask(__name__)

# ============================================
# LOAD TRAINED MODEL & ALL PKL FILES
# ============================================
base_dir = os.path.dirname(os.path.abspath(__file__))

model = pickle.load(open(os.path.join(base_dir, "model.pkl"), "rb"))
word_vectorizer = pickle.load(open(os.path.join(base_dir, "word_vectorizer.pkl"), "rb"))
char_vectorizer = pickle.load(open(os.path.join(base_dir, "char_vectorizer.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(base_dir, "scaler.pkl"), "rb"))

driver = None  # Global Selenium driver


# ============================================
# TEXT CLEANING FUNCTION
# ============================================
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text


# ============================================
# EXTRACT ASIN FROM AMAZON URL
# ============================================
def extract_asin(url):
    match = re.search(r"/dp/([A-Z0-9]{10})", url)
    if match:
        return match.group(1)
    return None


# ============================================
# LOGIN ROUTE
# ============================================
@app.route("/login")
def login():
    global driver

    if driver is not None:
        return redirect(url_for("home"))

    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    options.page_load_strategy = "eager"

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options
    )

    driver.get("https://www.amazon.in")
    return redirect(url_for("home"))


# ============================================
# LOGOUT ROUTE
# ============================================
@app.route("/logout")
def logout():
    global driver
    if driver:
        driver.quit()
        driver = None
    return redirect(url_for("home"))


# ============================================
# SCRAPE AMAZON REVIEWS
# ============================================
def scrape_amazon(product_url):
    global driver

    asin = extract_asin(product_url)
    if not asin:
        return None, None

    all_reviews = []
    seen_texts = set()

    wait_product = WebDriverWait(driver, 6)
    wait_review = WebDriverWait(driver, 6)

    driver.get(product_url)

    try:
        wait_product.until(EC.presence_of_element_located((By.ID, "productTitle")))
        product_title = driver.find_element(By.ID, "productTitle").text.strip()
    except:
        product_title = "Amazon Product"

    # Go to reviews page
    review_url = f"https://www.amazon.in/product-reviews/{asin}/?reviewerType=all_reviews&sortBy=recent"
    driver.get(review_url)

    max_reviews = 150
    prev_count = 0

    while len(all_reviews) < max_reviews:

        try:
            wait_review.until(EC.presence_of_all_elements_located(
                (By.CSS_SELECTOR, "span[data-hook='review-body']")
            ))
        except:
            break

        review_elements = driver.find_elements(By.CSS_SELECTOR, "span[data-hook='review-body']")

        for r in review_elements:
            text = r.text.strip()
            key = clean_text(text)[:500]

            if text and key not in seen_texts:
                seen_texts.add(key)
                all_reviews.append(text)

            if len(all_reviews) >= max_reviews:
                break

        print("Collected:", len(all_reviews))

        new_count = len(all_reviews)

        # SLOW SCROLL
        for _ in range(5):
            driver.execute_script("window.scrollBy(0, 400);")
            time.sleep(1.5)

        driver.execute_script("window.scrollBy(0, 800);")
        time.sleep(2)

        clicked = False

        # CLICK "SHOW MORE REVIEWS"
        try:
            buttons = driver.find_elements(
                By.XPATH,
                "//*[contains(text(),'Show') and contains(text(),'review')]"
            )

            for btn in buttons:
                if btn.is_displayed():
                    driver.execute_script("arguments[0].scrollIntoView({block:'center'});", btn)
                    time.sleep(2)

                    try:
                        btn.click()
                    except:
                        driver.execute_script("arguments[0].click();", btn)

                    time.sleep(3)
                    clicked = True
                    break

        except Exception as e:
            print("Show More error:", e)

        # TRY NEXT BUTTON
        if not clicked:
            try:
                next_btn = driver.find_element(By.CSS_SELECTOR, "li.a-last a")
                if next_btn.is_enabled():
                    driver.execute_script("arguments[0].click();", next_btn)
                    time.sleep(3)
                    clicked = True
            except:
                pass

        # STOP CONDITION
        if not clicked and new_count == prev_count:
            break

        prev_count = new_count

    return all_reviews, product_title


# ============================================
# HOME ROUTE
# ============================================
@app.route("/")
def home():
    return render_template("index.html", logged_in=driver is not None)


# ============================================
# ANALYZE ROUTE
# ============================================
@app.route("/analyze", methods=["POST"])
def analyze():
    global driver

    if driver is None:
        return render_template("index.html",
                               error="Please login first.",
                               logged_in=False)

    product_link = request.form.get("product_link", "").strip()

    if not product_link.startswith("http"):
        product_link = "https://" + product_link

    reviews, product_title = scrape_amazon(product_link)

    if reviews is None:
        return render_template("index.html",
                               error="Invalid Amazon link.",
                               logged_in=True)

    if len(reviews) == 0:
        return render_template("index.html",
                               error="No reviews found.",
                               logged_in=True)

    df = pd.DataFrame(reviews, columns=["review"])
    df["clean"] = df["review"].apply(clean_text)

    # ============================================
    # ML PIPELINE (FIXED)
    # ============================================
    try:
        # TEXT FEATURES
        X_word = word_vectorizer.transform(df["clean"])
        X_char = char_vectorizer.transform(df["clean"])
        X_text = hstack([X_word, X_char])

        # NUMERIC FEATURES
        df["rating"] = 4
        df["helpful_vote"] = 1
        df["verified_purchase"] = 1
        df["user_review_burst"] = 0

        df["review_length"] = df["review"].apply(len)
        df["word_count"] = df["review"].apply(lambda x: len(x.split()))

        # IMPORTANT FIX
        df["exclamation_count"] = df["review"].apply(lambda x: x.count("!"))
        df["uppercase_ratio"] = df["review"].apply(
            lambda x: sum(1 for c in x if c.isupper()) / (len(x)+1)
        )

        extra = df[[
            "rating",
            "helpful_vote",
            "verified_purchase",
            "review_length",
            "exclamation_count",
            "uppercase_ratio",
            "word_count",
            "user_review_burst"
        ]]

        # SCALE ONLY NUMERIC
        extra_scaled = scaler.transform(extra)

        # FINAL INPUT
        X_final = hstack([X_text, extra_scaled])

        # PREDICT
        predictions = model.predict(X_final)

    except Exception as e:
        return render_template("index.html",
                               error=f"Model error: {str(e)}",
                               logged_in=True)

    predictions = pd.Series(predictions).astype(str).str.lower()
    normalized_predictions = predictions.apply(
        lambda p: "fake" if p in ["fake", "1"] else "genuine"
    )

    total = len(normalized_predictions)
    fake_count = (normalized_predictions == "fake").sum()
    genuine_count = total - fake_count

    fake_percentage = round((fake_count / total) * 100, 2)
    genuine_percentage = round((genuine_count / total) * 100, 2)

    df["prediction"] = normalized_predictions

    # ============================================
    # KEYWORD ANALYSIS
    # ============================================
    stop_words = {"this","that","with","have","very","from","they","them","your","about",
                  "there","would","could","should","been","were","when","what","will",
                  "also","just","only","really","after","before","than","then","into",
                  "because","amazon","product","review","reviews","good","best"}

    fake_tokens = []
    for text in df[df["prediction"] == "fake"]["clean"]:
        fake_tokens.extend(
            word for word in text.split()
            if len(word) > 3 and word.isalpha() and word not in stop_words
        )

    keyword_counts = Counter(fake_tokens).most_common(8)
    keyword_labels = [k[0] for k in keyword_counts] if keyword_counts else ["No terms"]
    keyword_values = [k[1] for k in keyword_counts] if keyword_counts else [0]

    review_table = df[["review", "prediction"]].to_dict(orient="records")

    return render_template("index.html",
                           product=product_title,
                           total=total,
                           fake=fake_count,
                           genuine=genuine_count,
                           fake_percentage=fake_percentage,
                           genuine_percentage=genuine_percentage,
                           keyword_labels=keyword_labels,
                           keyword_values=keyword_values,
                           reviews=review_table,
                           show_results=True,
                           logged_in=True)


# ============================================
# RUN APP
# ============================================
if __name__ == "__main__":
    app.run(debug=True, port=8010)