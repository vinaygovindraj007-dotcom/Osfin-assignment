from src.preprocessing import load_and_preprocess
from src.matcher import iterative_matching, unique_amount_matching, hungarian_matching
from src.evaluation import evaluate, evaluate_by_method, confidence_distribution
import pandas as pd
import os

# Get the project root directory (same directory as main.py)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------
# Main Execution Pipeline
# ------------------------------------------------------------
# Coordinates full reconciliation workflow:
# - Loads & preprocesses data
# - Saves cleaned datasets
# - Runs iterative matching
# - Evaluates performance
# - Saves final matches & metrics report
# ------------------------------------------------------------

def main():
    print("Loading and preprocessing data...")
    bank_df, check_df = load_and_preprocess(
        os.path.join(PROJECT_ROOT, "data/raw/bank_statements.csv"),
        os.path.join(PROJECT_ROOT, "data/raw/check_register.csv")
    )

    print(f"Bank transactions: {len(bank_df)}")
    print(f"Check register transactions: {len(check_df)}")

    # Save preprocessed datasets
    preprocessed_bank_path = os.path.join(PROJECT_ROOT, "data/output/preprocessed_bank.csv")
    preprocessed_check_path = os.path.join(PROJECT_ROOT, "data/output/preprocessed_check.csv")

    os.makedirs(os.path.dirname(preprocessed_bank_path), exist_ok=True)

    bank_df.to_csv(preprocessed_bank_path, index=False)
    check_df.to_csv(preprocessed_check_path, index=False)

    print(f"\nSaved preprocessed bank data to {preprocessed_bank_path}")
    print(f"Saved preprocessed check data to {preprocessed_check_path}")


    print("\n" + "="*50)
    print("Running iterative matching pipeline...")
    print("="*50)

    final_matches = iterative_matching(bank_df, check_df, iterations=3)

    final_matches = final_matches.sort_values("confidence", ascending=False)
    final_matches = final_matches.drop_duplicates(subset=["bank_id"], keep="first")
    final_matches = final_matches.drop_duplicates(subset=["check_id"], keep="first")

    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)

    metrics = evaluate(final_matches)
    print(f"\nOverall Metrics:")
    print(f"  Matched: {metrics['matched']} / {metrics['total_expected']}")
    print(f"  Estimated Correct: {metrics['estimated_correct']}")
    print(f"  Precision: {metrics['precision']}")
    print(f"  Recall: {metrics['recall']}")
    print(f"  F1 Score: {metrics['f1']}")

    print(f"\nBy Method:")
    method_stats = evaluate_by_method(final_matches)
    for method, stats in method_stats.items():
        print(f"  {method}: {stats['count']} matches, avg conf: {stats['avg_confidence']}")

    print(f"\nConfidence Distribution:")
    conf_dist = confidence_distribution(final_matches)
    for bin_name, count in conf_dist.items():
        print(f"  {bin_name}: {count}")

    # Save results
    output_path = os.path.join(PROJECT_ROOT, "data/output/final_matches.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_matches.to_csv(output_path, index=False)
    print(f"\nSaved {len(final_matches)} matches to {output_path}")

    # Save detailed report
    report = {
        "metrics": metrics,
        "by_method": method_stats,
        "confidence_distribution": conf_dist
    }
    metrics_path = os.path.join(PROJECT_ROOT, "data/output/metrics_report.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"Saved metrics report to {metrics_path}")

# ------------------------------------------------------------
# Iterative Improvement Demonstration
# ------------------------------------------------------------
# Demonstrates performance improvement by:
# - Running initial matching
# - Using high-confidence matches as validated input
# - Re-running iterative matching
# Shows improvement in metrics across phases.
# ------------------------------------------------------------

def demo_iterative_improvement():
    print("\n" + "="*50)
    print("Demonstrating Iterative Improvement")
    print("="*50)

    bank_df, check_df = load_and_preprocess(
        os.path.join(PROJECT_ROOT, "data/raw/bank_statements.csv"),
        os.path.join(PROJECT_ROOT, "data/raw/check_register.csv")
    )

    print("\nPhase 1: Initial matching (no validated matches)...")
    matches_v1 = iterative_matching(bank_df, check_df, validated_matches=None, iterations=2)
    matches_v1 = matches_v1.drop_duplicates(subset=["bank_id"], keep="first")
    matches_v1 = matches_v1.drop_duplicates(subset=["check_id"], keep="first")
    metrics_v1 = evaluate(matches_v1)
    print(f"  Matches: {metrics_v1['matched']}, F1: {metrics_v1['f1']}")

    print("\nPhase 2: Using high-confidence matches as validated...")
    high_conf_matches = matches_v1[matches_v1["confidence"] >= 0.7].copy()
    high_conf_matches["method"] = "validated"

    matches_v2 = iterative_matching(bank_df, check_df, validated_matches=high_conf_matches, iterations=3)
    matches_v2 = matches_v2.drop_duplicates(subset=["bank_id"], keep="first")
    matches_v2 = matches_v2.drop_duplicates(subset=["check_id"], keep="first")
    metrics_v2 = evaluate(matches_v2)
    print(f"  Matches: {metrics_v2['matched']}, F1: {metrics_v2['f1']}")

    print(f"\nImprovement: {metrics_v2['matched'] - metrics_v1['matched']} additional matches")


if __name__ == "__main__":
    main()
