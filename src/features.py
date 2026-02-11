import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

model = SentenceTransformer("all-MiniLM-L6-v2")

# ------------------------------------------------------------
# Text Embedding Generator
# ------------------------------------------------------------
# Converts cleaned transaction descriptions into
# dense vector embeddings using SentenceTransformer.
# Used for semantic similarity comparison.
# ------------------------------------------------------------

def generate_text_embeddings(texts):
    return model.encode(texts, show_progress_bar=False)

# ------------------------------------------------------------
# Pairwise Similarity Feature Computation
# ------------------------------------------------------------
# Computes multiple similarity features between
# a bank transaction and a check transaction:
# - Text similarity (cosine similarity)
# - Amount difference & normalized difference
# - Date difference & order correctness
# - Transaction type match
# - Amount sign match
# Returns structured feature dictionary.
# ------------------------------------------------------------

def compute_similarity_features(bank_row, check_row, bank_emb, check_emb):
    text_sim = cosine_similarity(
        bank_emb.reshape(1, -1),
        check_emb.reshape(1, -1)
    )[0][0]

    amount_diff = abs(bank_row["amount"] - check_row["amount"])
    # Normalize amount difference relative to transaction size
    max_amount = max(abs(bank_row["amount"]), abs(check_row["amount"]), 1)
    normalized_amount_diff = amount_diff / max_amount

    date_diff = abs((bank_row["date"] - check_row["date"]).days)

    # Check if bank date is after check date (expected pattern)
    date_order_correct = 1 if bank_row["date"] >= check_row["date"] else 0

    type_match = 1 if bank_row["type"] == check_row["type"] else 0

    # Amount sign match (both positive or both negative)
    sign_match = 1 if (bank_row["amount"] * check_row["amount"]) > 0 else 0

    return {
        "text_similarity": text_sim,
        "amount_difference": amount_diff,
        "normalized_amount_diff": normalized_amount_diff,
        "date_difference": date_diff,
        "date_order_correct": date_order_correct,
        "type_match": type_match,
        "sign_match": sign_match
    }

# ------------------------------------------------------------
# Confidence Score Calculation
# ------------------------------------------------------------
# Combines similarity features using weighted scoring.
# Converts raw features into normalized scores and
# computes final confidence value (0 to 1).
# Higher score → Higher match likelihood.
# ------------------------------------------------------------

def compute_confidence_score(features, weights=None):
    """Compute confidence score from features using weighted combination."""
    if weights is None:
        weights = {
            "text_similarity": 0.35,
            "amount_score": 0.30,
            "date_score": 0.15,
            "type_match": 0.10,
            "date_order": 0.05,
            "sign_match": 0.05
        }

    # Convert features to scores (higher is better)
    amount_score = max(0, 1 - features["normalized_amount_diff"] * 10)  # Penalize >10% diff heavily
    date_score = max(0, 1 - features["date_difference"] / 10)  # Penalize >10 day diff

    confidence = (
        weights["text_similarity"] * features["text_similarity"] +
        weights["amount_score"] * amount_score +
        weights["date_score"] * date_score +
        weights["type_match"] * features["type_match"] +
        weights["date_order"] * features["date_order_correct"] +
        weights["sign_match"] * features["sign_match"]
    )

    return max(0, min(1, confidence))  # Clamp to [0, 1]

# ------------------------------------------------------------
# Similarity Matrix Construction
# ------------------------------------------------------------
# Builds full similarity matrix between all
# bank and check transactions.
# - Computes confidence score for every pair
# - Returns similarity matrix and feature matrix
# Used for optimal matching algorithms.
# ------------------------------------------------------------

def build_similarity_matrix(bank_df, check_df, bank_embeddings, check_embeddings):
    """Build a similarity matrix between all bank and check transactions."""
    n_bank = len(bank_df)
    n_check = len(check_df)

    similarity_matrix = np.zeros((n_bank, n_check))
    feature_matrix = [[None for _ in range(n_check)] for _ in range(n_bank)]

    for i, bank_row in bank_df.iterrows():
        for j, check_row in check_df.iterrows():
            features = compute_similarity_features(
                bank_row, check_row,
                bank_embeddings[i], check_embeddings[j]
            )
            confidence = compute_confidence_score(features)
            similarity_matrix[i, j] = confidence
            feature_matrix[i][j] = features

    return similarity_matrix, feature_matrix
