import pandas as pd
import re

# ------------------------------------------------------------
# Text Cleaning Utility
# ------------------------------------------------------------
# Cleans raw transaction description text by:
# - Converting to lowercase
# - Removing special characters and punctuation
# - Removing extra spaces
# - Handling missing values safely
# Returns standardized clean text for NLP processing.
# ------------------------------------------------------------

def clean_description(text: str) -> str:
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ------------------------------------------------------------
# Transaction Type Normalization
# ------------------------------------------------------------
# Standardizes transaction types into consistent format:
# - Converts DEBIT/DR → DR
# - Converts CREDIT/CR → CR
# - Handles missing values safely
# Ensures consistency across datasets before matching.
# ------------------------------------------------------------

def normalize_transaction_type(txn_type: str) -> str:
    if pd.isna(txn_type):
        return ""
    txn_type = txn_type.upper()
    if txn_type in ["DEBIT", "DR"]:
        return "DR"
    if txn_type in ["CREDIT", "CR"]:
        return "CR"
    return txn_type

# ------------------------------------------------------------
# Data Loading & Preprocessing Pipeline
# ------------------------------------------------------------
# Loads bank and check datasets from CSV files and:
# - Parses date columns into datetime
# - Rounds monetary amounts to 2 decimals
# - Normalizes transaction types
# - Cleans transaction descriptions
# Returns preprocessed DataFrames ready for matching.
# ------------------------------------------------------------

def load_and_preprocess(bank_path: str, check_path: str):
    bank_df = pd.read_csv(bank_path)
    check_df = pd.read_csv(check_path)

    # Parse dates
    bank_df["date"] = pd.to_datetime(bank_df["date"])
    check_df["date"] = pd.to_datetime(check_df["date"])

    # Normalize amounts
    bank_df["amount"] = bank_df["amount"].round(2)
    check_df["amount"] = check_df["amount"].round(2)

    # Normalize transaction types
    bank_df["type"] = bank_df["type"].apply(normalize_transaction_type)
    check_df["type"] = check_df["type"].apply(normalize_transaction_type)

    # Clean descriptions
    bank_df["clean_description"] = bank_df["description"].apply(clean_description)
    check_df["clean_description"] = check_df["description"].apply(clean_description)

    return bank_df, check_df
