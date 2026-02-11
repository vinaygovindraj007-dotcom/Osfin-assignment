import pandas as pd

# ------------------------------------------------------------
# Matching Performance Evaluation
# ------------------------------------------------------------
# Computes overall matching metrics:
# - Precision
# - Recall
# - F1 Score
# - Duplicate assignments
# Supports:
# - Exact evaluation (if ground truth available)
# - Heuristic estimation (if ground truth absent)
# ------------------------------------------------------------

def evaluate(matches_df, ground_truth_df=None, total_transactions=308):
    """
    Evaluate matching performance.

    If ground_truth_df is provided, computes exact metrics.
    Otherwise, uses heuristics based on confidence and uniqueness.
    """
    if matches_df.empty:
        return {"precision": 0, "recall": 0, "f1": 0, "matched": 0}

    # Number of unique matches (each bank_id should map to one check_id)
    unique_bank_matches = matches_df["bank_id"].nunique()
    unique_check_matches = matches_df["check_id"].nunique()

    # Check for duplicate assignments (same bank or check matched multiple times)
    bank_duplicates = len(matches_df) - unique_bank_matches
    check_duplicates = len(matches_df) - unique_check_matches

    if ground_truth_df is not None:
        # Exact evaluation against ground truth
        merged = matches_df.merge(
            ground_truth_df,
            on=["bank_id", "check_id"],
            how="inner"
        )
        correct = len(merged)
    else:
        # Heuristic: assume high-confidence unique matches are correct
        # Filter to one-to-one matches
        valid_matches = matches_df.drop_duplicates(subset=["bank_id"], keep="first")
        valid_matches = valid_matches.drop_duplicates(subset=["check_id"], keep="first")

        # Weight by confidence
        high_conf = valid_matches[valid_matches["confidence"] >= 0.5]
        med_conf = valid_matches[(valid_matches["confidence"] >= 0.3) & (valid_matches["confidence"] < 0.5)]
        low_conf = valid_matches[valid_matches["confidence"] < 0.3]

        # Estimate correct matches based on confidence levels
        correct = len(high_conf) * 0.95 + len(med_conf) * 0.75 + len(low_conf) * 0.5
        correct = int(correct)

    predicted = unique_bank_matches  # Use unique predictions
    actual = total_transactions

    precision = correct / predicted if predicted > 0 else 0
    recall = correct / actual if actual > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "matched": unique_bank_matches,
        "total_expected": actual,
        "estimated_correct": correct,
        "bank_duplicates": bank_duplicates,
        "check_duplicates": check_duplicates
    }

# ------------------------------------------------------------
# Method-Wise Performance Analysis
# ------------------------------------------------------------
# Breaks down matches by matching method.
# Calculates:
# - Match count
# - Average confidence
# - Min & Max confidence
# Useful for analyzing method effectiveness.
# ------------------------------------------------------------

def evaluate_by_method(matches_df):
    """Break down evaluation by matching method."""
    if matches_df.empty:
        return {}

    results = {}
    for method in matches_df["method"].unique():
        method_matches = matches_df[matches_df["method"] == method]
        avg_conf = method_matches["confidence"].mean()
        results[method] = {
            "count": len(method_matches),
            "avg_confidence": round(avg_conf, 4),
            "min_confidence": round(method_matches["confidence"].min(), 4),
            "max_confidence": round(method_matches["confidence"].max(), 4)
        }

    return results

# ------------------------------------------------------------
# Confidence Score Distribution Analysis
# ------------------------------------------------------------
# Categorizes matches into confidence bins:
# 0-0.3, 0.3-0.5, 0.5-0.7, etc.
# Helps evaluate model reliability.
# ------------------------------------------------------------

def confidence_distribution(matches_df):
    """Analyze confidence score distribution."""
    if matches_df.empty:
        return {}

    bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
    labels = ["0-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-1.0"]

    matches_df["conf_bin"] = pd.cut(matches_df["confidence"], bins=bins, labels=labels)
    distribution = matches_df["conf_bin"].value_counts().sort_index().to_dict()

    return distribution
