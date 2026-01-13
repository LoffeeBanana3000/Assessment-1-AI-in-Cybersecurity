# =====================================================
# Rule-Based Spam Email Filtering Comparison (with Reliability Testing)
# =====================================================

import pandas as pd
import re
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -----------------------------------------------------
# 1. Load Dataset
# -----------------------------------------------------
df = pd.read_csv("emails.csv")

# -----------------------------------------------------
# 2. Define Algorithms
# -----------------------------------------------------

# --- Algorithm 1: Keyword-Based Spam Filter ---
def keyword_based_filter(email_text):
    spam_keywords = [
        'free', 'win', 'winner', 'cash', 'prize', 'money', 'urgent',
        'offer', 'credit', 'buy now', 'click here', 'subscribe',
        'limited time', 'deal', 'discount', 'claim', 'lottery'
    ]
    text = email_text.lower()
    return int(any(word in text for word in spam_keywords))


# --- Algorithm 2: Pattern-Based Spam Filter ---
def pattern_based_filter(email_text):
    patterns = [
        r"\$\d+",                      # money patterns like $100
        r"(free|winner|win|prize)",    # common spam words
        r"(click\s?here|visit\s?now)", # CTA patterns
        r"\d{5,}",                     # long numeric strings
        r"(https?:\/\/|www\.)",        # links
        r"(buy\s?now|order\s?now|limited\s?offer)",
        r"[A-Z]{5,}",                  # shouting in uppercase
    ]
    text = email_text.lower()
    return int(any(re.search(p, text) for p in patterns))


# -----------------------------------------------------
# 3. Evaluate Function (with Reliability)
# -----------------------------------------------------
def evaluate_model(func, data, runs=5):
    """Run the model multiple times to assess reliability."""
    metrics = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1-Score': [], 'Runtime (s)': []}

    for i in range(runs):
        start = time.time()
        preds = data['text'].apply(func)
        runtime = time.time() - start

        metrics['Accuracy'].append(accuracy_score(data['spam'], preds))
        metrics['Precision'].append(precision_score(data['spam'], preds))
        metrics['Recall'].append(recall_score(data['spam'], preds))
        metrics['F1-Score'].append(f1_score(data['spam'], preds))
        metrics['Runtime (s)'].append(runtime)

    # Compute averages and variance (for reliability)
    results = {metric: np.mean(values) for metric, values in metrics.items()}
    variance = {metric + ' Var': np.var(values) for metric, values in metrics.items()}
    results.update(variance)
    return results


# -----------------------------------------------------
# 4. Run Both Filters
# -----------------------------------------------------
print("\nRunning Keyword-Based Algorithm...")
keyword_results = evaluate_model(keyword_based_filter, df)

print("\nRunning Pattern-Based Algorithm...")
pattern_results = evaluate_model(pattern_based_filter, df)

# -----------------------------------------------------
# 5. Display Results
# -----------------------------------------------------
results_df = pd.DataFrame([keyword_results, pattern_results],
                          index=['Keyword-Based', 'Pattern-Based'])

print("\n=== Comparative Results (with Reliability) ===")
print(results_df)

# -----------------------------------------------------
# 6. Save Results
# -----------------------------------------------------
results_df.to_csv("results_with_reliability.csv", index=True)
print("\nResults saved as 'results_with_reliability.csv'")
