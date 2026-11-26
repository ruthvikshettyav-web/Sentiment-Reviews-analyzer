"""
AI-Based Sentiment Analyzer
IDLE-friendly single-file project.

Features:
- Manual input or file (TXT/CSV)
- Text cleaning (lowercase, remove URLs, punctuation, stopwords)
- Uses Hugging Face pipeline ("sentiment-analysis")
- Prints line-by-line results and summary
- Saves results to sentiment_results.csv

Usage:
python sentiment_analyzer.py
"""

# ---------------------------
# Imports & Setup
# ---------------------------
from transformers import pipeline
import nltk
import pandas as pd
import re
import os
import sys
from collections import Counter
from datetime import datetime

# ---------------------------
# Ensure NLTK resources (download if not present)
# ---------------------------
def ensure_nltk():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)

ensure_nltk()
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

STOPWORDS = set(stopwords.words('english'))

# ---------------------------
# Text cleaning function
# ---------------------------
def clean_text(text):
    """
    Basic cleaning pipeline:
    - to lowercase
    - remove URLs
    - remove non-alphabetic characters (keeps spaces)
    - tokenize and remove stopwords
    - return cleaned string
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.strip()
    text = text.lower()
    # remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    # remove email-like tokens
    text = re.sub(r'\S+@\S+', ' ', text)
    # remove non-alphabetic characters (keeps spaces)
    text = re.sub(r'[^a-z\s]', ' ', text)
    # collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # tokenize
    tokens = word_tokenize(text)
    # remove stopwords (optional: keep small words if you prefer)
    tokens = [t for t in tokens if t not in STOPWORDS]
    cleaned = ' '.join(tokens)
    return cleaned

# ---------------------------
# Simple helper: read txt file
# ---------------------------
def read_txt_lines(filename):
    texts = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts

# ---------------------------
# Model initialization
# ---------------------------
def load_model():
    """
    Loads the default sentiment-analysis pipeline.
    Note: First run will download model weights (may take time).
    """
    print("Loading model (first time may download weights)...")
    try:
        analyzer = pipeline("sentiment-analysis")
    except Exception as e:
        print("Error loading model:", e)
        print("Make sure 'transformers' and 'torch' installed and you have internet.")
        sys.exit(1)
    print("Model loaded.")
    return analyzer

# ---------------------------
# Main processing
# ---------------------------
def analyze_texts(texts, analyzer, batch_size=16):
    """
    texts: list of original texts
    analyzer: Hugging Face pipeline
    batch_size: how many to pass to pipeline at once (speed)
    Returns: list of dicts with Text, Cleaned_Text, Sentiment, Confidence
    """
    results = []
    # We'll iterate in batches to be efficient
    n = len(texts)
    for i in range(0, n, batch_size):
        batch = texts[i:i+batch_size]
        cleaned_batch = [clean_text(t) for t in batch]
        # For empty cleaned strings, pipeline may misbehave; replace with original minimal token
        prepared = [cb if cb.strip() != '' else 'emptytext' for cb in cleaned_batch]
        try:
            preds = analyzer(prepared)
        except Exception as e:
            # fallback: analyze one by one
            preds = []
            for item in prepared:
                try:
                    preds.append(analyzer(item)[0])
                except Exception:
                    preds.append({'label': 'ERROR', 'score': 0.0})
        for orig, cln, pred in zip(batch, cleaned_batch, preds):
            label = pred.get('label', 'UNKNOWN')
            score = pred.get('score', 0.0)
            results.append({
                "Text": orig,
                "Cleaned_Text": cln,
                "Sentiment": label,
                "Confidence": round(score * 100, 2)  # percent
            })
    return results

# ---------------------------
# Summary & save
# ---------------------------
def summarize_and_save(results, out_filename="sentiment_results.csv"):
    df = pd.DataFrame(results)
    if df.empty:
        print("No results to save.")
        return
    # Save CSV
    df.to_csv(out_filename, index=False, encoding='utf-8')
    # Summary counts
    counts = df['Sentiment'].value_counts().to_dict()
    total = len(df)
    print("\n--- Summary ---")
    for label, cnt in counts.items():
        pct = round((cnt / total) * 100, 2)
        print(f"{label}: {cnt} ({pct}%)")
    # Average confidence per label
    print("\nAverage confidence per label:")
    avg_conf = df.groupby('Sentiment')['Confidence'].mean().round(2).to_dict()
    for label, avg in avg_conf.items():
        print(f"{label}: {avg}%")
    # Top 5 most confident examples (any label)
    top5 = df.sort_values(by='Confidence', ascending=False).head(5)
    print("\nTop 5 confident predictions (Confidence | Sentiment | Text):")
    for _, row in top5.iterrows():
        txt = row['Text']
        if len(txt) > 80:
            txt = txt[:77] + "..."
        print(f"{row['Confidence']}% | {row['Sentiment']} | {txt}")
    print(f"\nResults saved to: {out_filename}")

# ---------------------------
# CLI / Interaction
# ---------------------------
def main():
    print("\nAI-Based Sentiment Analyzer (IDLE-friendly)\n")
    print("Choose input method:")
    print("1 - Manual input (type lines, 'exit' to finish)")
    print("2 - Text file (reviews.txt, each line is a review)")
    print("3 - CSV file (e.g., reviews.csv with a text column)\n")
    choice = input("Enter 1 / 2 / 3: ").strip()

    texts = []
    if choice == '1':
        print("\nEnter lines. Type 'exit' and press Enter when done.")
        while True:
            line = input("> ")
            if line.strip().lower() == 'exit':
                break
            if line.strip():
                texts.append(line.strip())
    elif choice == '2':
        filename = input("Enter text filename (e.g., reviews.txt): ").strip()
        if not os.path.exists(filename):
            print("File not found:", filename)
            return
        texts = read_txt_lines(filename)
    elif choice == '3':
        filename = input("Enter CSV filename (e.g., reviews.csv): ").strip()
        if not os.path.exists(filename):
            print("File not found:", filename)
            return
        try:
            df = pd.read_csv(filename, encoding='utf-8')
        except Exception as e:
            print("Error reading CSV:", e)
            return
        print("Columns in CSV:", list(df.columns))
        col = input("Enter column name that has the text: ").strip()
        if col not in df.columns:
            print("Column not found:", col)
            return
        texts = df[col].dropna().astype(str).tolist()
    else:
        print("Invalid option. Exiting.")
        return

    if not texts:
        print("No texts to analyze. Exiting.")
        return

    # Load model
    analyzer = load_model()

    # Analyze
    start = datetime.now()
    results = analyze_texts(texts, analyzer, batch_size=16)
    end = datetime.now()
    took = (end - start).total_seconds()
    print(f"\nProcessed {len(results)} items in {round(took,2)} seconds.\n")

    # Save + summary
    summarize_and_save(results, out_filename="sentiment_results.csv")
    print("\n--- Done ---\n")

if __name__ == "__main__":
    main()
