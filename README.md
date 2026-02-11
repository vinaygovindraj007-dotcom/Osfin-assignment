🏦 Intelligent Transaction Reconciliation System
📌 Overview

This project implements an intelligent Bank-to-Check Transaction Reconciliation System that automatically matches transactions between:

bank_statements.csv

check_register.csv

The system combines rule-based logic, semantic similarity (NLP embeddings), and optimization algorithms to produce high-quality one-to-one matches with confidence scores.

The goal is to simulate a real-world financial reconciliation workflow using scalable and explainable techniques.

🚀 Key Highlights

Multi-phase matching pipeline (rule-based + optimization)

Semantic similarity using Sentence Transformers

Weighted confidence scoring model

Hungarian Algorithm for optimal bipartite matching

Greedy fallback strategy

Iterative refinement using weak supervision

Automated evaluation (Precision, Recall, F1 Score)

Confidence distribution analysis

🧠 System Architecture

The reconciliation process runs in multiple stages:

Phase 1 — High Precision Matching

Unique amount matching within tolerance

Strict date and transaction type validation

Phase 2 — Global Optimization

Text embeddings generated using all-MiniLM-L6-v2

Multi-feature similarity scoring

Hungarian algorithm to ensure optimal one-to-one mapping

Phase 3 — Greedy Refinement

Captures remaining high-confidence pairs

Phase 4 — Iterative Improvement

Uses high-confidence matches as validated signals

Refines matching across multiple iterations

Each match is assigned a confidence score between 0 and 1.

📊 Evaluation Metrics

The system evaluates performance using:

Precision

Recall

F1 Score

Duplicate detection

Method-wise performance breakdown

Confidence score distribution

This allows performance monitoring even when ground truth data is unavailable (heuristic-based estimation supported).

🛠️ Tech Stack

Python 3.9+

Pandas

NumPy

Scikit-learn

Sentence Transformers

PyTorch

SciPy

⚙️ Installation
git clone <repo-link>
cd project
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
pip install -r requirements.txt

▶️ Running the Project
python main.py


Outputs:

Preprocessed datasets

Final matched transactions

Evaluation metrics report

💡 Design Principles

Explainability – Each match is backed by interpretable similarity features

Modularity – Clear separation of preprocessing, feature engineering, matching, and evaluation

Scalability – Optimization-based matching ensures global consistency

Practicality – Mimics real financial reconciliation constraints

🎯 Real-World Applications

Bank reconciliation automation

Audit support systems

Accounting workflow optimization

Financial anomaly detection pipelines

Intelligent transaction matching engines

📈 Future Improvements

Learnable weight optimization (supervised training)

Graph-based matching approaches

Model-based confidence calibration

Dashboard visualization for reconciliation monitoring