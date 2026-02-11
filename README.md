# 🏦 Intelligent Transaction Reconciliation System

---

## 📌 Overview

This project implements an intelligent **Bank-to-Check Transaction Reconciliation System** that automatically matches transactions between:

- `bank_statements.csv`
- `check_register.csv`

The system combines **rule-based logic, semantic similarity (NLP embeddings), and optimization algorithms** to produce high-quality one-to-one matches with confidence scores.

The objective is to simulate a real-world financial reconciliation workflow using scalable, explainable, and modular techniques.

---

## 🚀 Key Highlights

- Multi-phase matching pipeline (rule-based + optimization)
- Semantic similarity using Sentence Transformers (`all-MiniLM-L6-v2`)
- Weighted confidence scoring model
- Hungarian Algorithm for optimal bipartite matching
- Greedy fallback strategy
- Iterative refinement using weak supervision
- Automated evaluation (Precision, Recall, F1 Score)
- Confidence distribution analysis

---

## 🧠 System Architecture

The reconciliation pipeline runs in multiple structured phases:

### Phase 1 — High Precision Matching
- Unique amount matching within tolerance  
- Strict date validation  
- Transaction type consistency checks  

### Phase 2 — Global Optimization
- Text embeddings generated using `all-MiniLM-L6-v2`
- Multi-feature similarity scoring:
  - Text similarity  
  - Amount difference  
  - Date difference  
  - Transaction type match  
- Hungarian algorithm ensures optimal one-to-one mapping  

### Phase 3 — Greedy Refinement
- Captures remaining high-confidence unmatched pairs  
- Prevents duplicate assignments  

### Phase 4 — Iterative Improvement
- Uses high-confidence matches as validated signals  
- Refines matching over multiple iterations  

Each match is assigned a **confidence score between 0 and 1** representing match reliability.

---

## 📊 Evaluation Metrics

The system evaluates performance using:

- Precision  
- Recall  
- F1 Score  
- Duplicate detection analysis  
- Method-wise performance breakdown  
- Confidence score distribution  

The evaluation module supports:
- Exact evaluation (when ground truth is available)
- Heuristic-based estimation (when ground truth is unavailable)

---

## 📂 Project Structure

```
project/
│
├── data/
│   ├── raw/
│   └── output/
│
├── src/
│   ├── preprocessing.py
│   ├── features.py
│   ├── matcher.py
│   └── evaluation.py
│
├── main.py
└── requirements.txt
```

---

## 🛠️ Tech Stack

- Python 3.9+
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- PyTorch
- SciPy

---

## ⚙️ Installation

```bash
git clone <repository-link>
cd project

python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

---

## ▶️ Running the Project

```bash
python main.py
```

### Outputs Generated

- Preprocessed datasets  
- Final matched transactions (`final_matches.csv`)  
- Evaluation metrics report  
- Confidence distribution summary  

---

## 💡 Design Principles

- **Explainability**  
  Each match is supported by interpretable similarity features.

- **Modularity**  
  Clear separation between preprocessing, feature engineering, matching, and evaluation.

- **Scalability**  
  Optimization-based matching ensures globally consistent one-to-one assignments.

- **Practicality**  
  Designed to reflect real financial reconciliation constraints and workflows.

---

## 🎯 Real-World Applications

- Bank reconciliation automation  
- Audit support systems  
- Accounting workflow optimization  
- Financial anomaly detection  
- Intelligent transaction matching engines  

---

## 📈 Future Improvements

- Learnable weight optimization (supervised training)
- Graph-based matching approaches
- Confidence calibration models
- Dashboard-based reconciliation monitoring
- Large-scale performance benchmarking
