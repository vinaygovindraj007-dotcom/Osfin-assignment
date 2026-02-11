import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment
from .features import (
    generate_text_embeddings,
    compute_similarity_features,
    compute_confidence_score,
    build_similarity_matrix
)
# ------------------------------------------------------------
# High-Precision Unique Amount Matching
# ------------------------------------------------------------
# Matches transactions where:
# - Amount is unique within tolerance
# - Transaction type matches
# - Date difference within acceptable range
# Designed for high precision initial matching phase.
# ------------------------------------------------------------

def unique_amount_matching(bank_df, check_df, tolerance=0.01):
    """Match transactions with unique amounts (within tolerance)."""
    matches = []

    for i, bank_row in bank_df.iterrows():
        bank_amt = bank_row["amount"]

        # Find check transactions within tolerance
        candidates = check_df[
            (abs(check_df["amount"] - bank_amt) <= tolerance) &
            (check_df["type"] == bank_row["type"])
        ]

        if len(candidates) == 1:
            check_row = candidates.iloc[0]
            date_diff = abs((bank_row["date"] - check_row["date"]).days)

            # Only match if date difference is reasonable (0-5 days expected)
            if date_diff <= 7:
                confidence = max(0.8, 1.0 - 0.03 * date_diff)
                matches.append({
                    "bank_id": bank_row["transaction_id"],
                    "check_id": check_row["transaction_id"],
                    "confidence": round(confidence, 4),
                    "method": "unique_amount"
                })

    # Remove duplicates (keep highest confidence)
    if matches:
        matches_df = pd.DataFrame(matches)
        matches_df = matches_df.sort_values("confidence", ascending=False)
        matches_df = matches_df.drop_duplicates(subset=["bank_id"], keep="first")
        matches_df = matches_df.drop_duplicates(subset=["check_id"], keep="first")
        return matches_df

    return pd.DataFrame(matches)

# ------------------------------------------------------------
# Optimal Bipartite Matching (Hungarian Algorithm)
# ------------------------------------------------------------
# Performs global optimal matching between
# unmatched bank and check transactions.
# - Uses confidence scores as similarity metric
# - Converts similarity to cost matrix
# - Applies Hungarian algorithm
# Returns optimal one-to-one matches.
# ------------------------------------------------------------

def hungarian_matching(bank_df, check_df, existing_matches=None, min_confidence=0.3):
    """Use Hungarian algorithm for optimal bipartite matching."""

    # Get embeddings
    bank_embeddings = generate_text_embeddings(bank_df["clean_description"].tolist())
    check_embeddings = generate_text_embeddings(check_df["clean_description"].tolist())

    # Determine which transactions are already matched
    if existing_matches is not None and not existing_matches.empty:
        matched_bank_ids = set(existing_matches["bank_id"])
        matched_check_ids = set(existing_matches["check_id"])
    else:
        matched_bank_ids = set()
        matched_check_ids = set()

    # Filter to unmatched transactions
    unmatched_bank = bank_df[~bank_df["transaction_id"].isin(matched_bank_ids)].reset_index(drop=True)
    unmatched_check = check_df[~check_df["transaction_id"].isin(matched_check_ids)].reset_index(drop=True)

    if len(unmatched_bank) == 0 or len(unmatched_check) == 0:
        return pd.DataFrame()

    # Get embeddings for unmatched only
    unmatched_bank_idx = bank_df[~bank_df["transaction_id"].isin(matched_bank_ids)].index.tolist()
    unmatched_check_idx = check_df[~check_df["transaction_id"].isin(matched_check_ids)].index.tolist()

    unmatched_bank_emb = bank_embeddings[unmatched_bank_idx]
    unmatched_check_emb = check_embeddings[unmatched_check_idx]

    # Build similarity matrix
    n_bank = len(unmatched_bank)
    n_check = len(unmatched_check)
    similarity_matrix = np.zeros((n_bank, n_check))

    for i in range(n_bank):
        for j in range(n_check):
            features = compute_similarity_features(
                unmatched_bank.iloc[i],
                unmatched_check.iloc[j],
                unmatched_bank_emb[i],
                unmatched_check_emb[j]
            )
            similarity_matrix[i, j] = compute_confidence_score(features)

    # Convert to cost matrix (Hungarian minimizes cost)
    cost_matrix = 1 - similarity_matrix

    # Pad matrix if not square
    max_dim = max(n_bank, n_check)
    padded_cost = np.ones((max_dim, max_dim))
    padded_cost[:n_bank, :n_check] = cost_matrix

    # Run Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(padded_cost)

    # Extract matches
    matches = []
    for i, j in zip(row_ind, col_ind):
        if i < n_bank and j < n_check:
            confidence = similarity_matrix[i, j]
            if confidence >= min_confidence:
                matches.append({
                    "bank_id": unmatched_bank.iloc[i]["transaction_id"],
                    "check_id": unmatched_check.iloc[j]["transaction_id"],
                    "confidence": round(confidence, 4),
                    "method": "hungarian"
                })

    return pd.DataFrame(matches)

# ------------------------------------------------------------
# Greedy Matching Strategy (Fallback)
# ------------------------------------------------------------
# Ranks all candidate pairs by confidence score
# and selects highest scoring pairs first
# while preventing duplicate assignments.
# Used for capturing remaining possible matches.
# ------------------------------------------------------------

def greedy_matching(bank_df, check_df, existing_matches=None, min_confidence=0.4):
    """Greedy matching as fallback - matches highest confidence pairs first."""

    bank_embeddings = generate_text_embeddings(bank_df["clean_description"].tolist())
    check_embeddings = generate_text_embeddings(check_df["clean_description"].tolist())

    if existing_matches is not None and not existing_matches.empty:
        matched_bank_ids = set(existing_matches["bank_id"])
        matched_check_ids = set(existing_matches["check_id"])
    else:
        matched_bank_ids = set()
        matched_check_ids = set()

    # Compute all pairwise scores
    all_pairs = []
    for i, bank_row in bank_df.iterrows():
        if bank_row["transaction_id"] in matched_bank_ids:
            continue

        for j, check_row in check_df.iterrows():
            if check_row["transaction_id"] in matched_check_ids:
                continue

            features = compute_similarity_features(
                bank_row, check_row,
                bank_embeddings[i], check_embeddings[j]
            )
            confidence = compute_confidence_score(features)

            if confidence >= min_confidence:
                all_pairs.append({
                    "bank_id": bank_row["transaction_id"],
                    "check_id": check_row["transaction_id"],
                    "confidence": confidence,
                    "bank_idx": i,
                    "check_idx": j
                })

    # Sort by confidence descending
    all_pairs.sort(key=lambda x: x["confidence"], reverse=True)

    # Greedily select non-conflicting matches
    matches = []
    used_bank = set()
    used_check = set()

    for pair in all_pairs:
        if pair["bank_id"] not in used_bank and pair["check_id"] not in used_check:
            matches.append({
                "bank_id": pair["bank_id"],
                "check_id": pair["check_id"],
                "confidence": round(pair["confidence"], 4),
                "method": "greedy"
            })
            used_bank.add(pair["bank_id"])
            used_check.add(pair["check_id"])

    return pd.DataFrame(matches)

# ------------------------------------------------------------
# Iterative Multi-Phase Matching Pipeline
# ------------------------------------------------------------
# Executes complete matching workflow:
# Phase 1: Unique amount matching (high precision)
# Phase 2+: Hungarian matching with decreasing thresholds
# Final: Greedy fallback matching
# Supports weak supervision via validated matches.
# Returns final consolidated matches.
# ------------------------------------------------------------

def iterative_matching(bank_df, check_df, validated_matches=None, iterations=3):
    """
    Iteratively improve matching using validated matches as training signal.
    This implements weak supervision by using high-confidence matches to refine weights.
    """

    # Start with unique amount matching (high precision)
    print("  Phase 1: Unique amount matching...")
    current_matches = unique_amount_matching(bank_df, check_df)
    print(f"    Found {len(current_matches)} unique amount matches")

    # Add any validated matches
    if validated_matches is not None and not validated_matches.empty:
        current_matches = pd.concat([current_matches, validated_matches], ignore_index=True)
        current_matches = current_matches.drop_duplicates(subset=["bank_id"], keep="first")
        current_matches = current_matches.drop_duplicates(subset=["check_id"], keep="first")

    # Iteratively apply Hungarian matching with decreasing confidence threshold
    for i in range(iterations):
        min_conf = max(0.25, 0.5 - i * 0.1)
        print(f"  Phase {i+2}: Hungarian matching (min_conf={min_conf})...")

        new_matches = hungarian_matching(
            bank_df, check_df,
            existing_matches=current_matches,
            min_confidence=min_conf
        )

        if not new_matches.empty:
            current_matches = pd.concat([current_matches, new_matches], ignore_index=True)
            print(f"    Added {len(new_matches)} new matches")
        else:
            print("    No new matches found")

    # Final greedy pass for any remaining
    print("  Final phase: Greedy matching for remaining...")
    remaining_matches = greedy_matching(
        bank_df, check_df,
        existing_matches=current_matches,
        min_confidence=0.2
    )

    if not remaining_matches.empty:
        current_matches = pd.concat([current_matches, remaining_matches], ignore_index=True)
        print(f"    Added {len(remaining_matches)} remaining matches")

    return current_matches


# ------------------------------------------------------------
# Legacy ML-Based Matching Wrapper
# ------------------------------------------------------------
# Maintained for backward compatibility.
# Internally calls Hungarian matching method.
# ------------------------------------------------------------

def ml_based_matching(bank_df, check_df, existing_matches):
    """Legacy function - now uses Hungarian matching."""
    return hungarian_matching(bank_df, check_df, existing_matches)
