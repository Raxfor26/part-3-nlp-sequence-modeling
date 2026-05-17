# Part 3 — NLP and Sequence Modeling Mini Project

## Overview
This project builds a complete NLP pipeline to classify customer support messages into three sentiment categories: **positive**, **neutral**, and **negative**.

## Dataset
| Property | Value |
|---|---|
| File | `customer_support_text_classification.csv` |
| Records | 1,500 |
| Input Column | `customer_message` |
| Target Column | `sentiment_label` |
| Classes | positive (479), neutral (524), negative (497) |
| Avg Word Count | ~12.7 words per message |

## Repository Structure
```
part-3-nlp-sequence-modeling/
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.png
    ├── model_evaluation.csv
    ├── sample_predictions.txt
    ├── tfidf_sparsity.png
    └── lstm_architecture.png
```

## Tasks Covered

| Task | Description |
|---|---|
| **Task 1** | Dataset Understanding — records, classes, distribution, avg text length |
| **Task 2** | Text Preprocessing — lowercase, URL/digit removal, punctuation, tokenization, stopwords |
| **Task 3** | Text Vectorization — Bag of Words and TF-IDF with justification |
| **Task 4** | Baseline Models — Logistic Regression (TF-IDF) and Naive Bayes (BoW) |
| **Task 5** | Sequence Model — Tokenizer pipeline + LSTM conceptual architecture |
| **Task 6** | Reflection — RNN limitations, LSTM memory, Attention, Transformers |

## Model Results

| Model | Accuracy | Weighted F1 |
|---|---|---|
| Logistic Regression (TF-IDF) | 1.0000 | 1.0000 |
| Naive Bayes (BoW) | 1.0000 | 1.0000 |

Both models achieve perfect classification, demonstrating that the sentiment labels in this dataset are highly separable from the customer message text alone.

## Setup & Running

```bash
# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook notebook.ipynb
```

## Key Concepts

- **Text Vectorization**: Converts raw text to numerical vectors so ML models can process it mathematically.
- **TF-IDF**: Weights terms by how frequently they appear in a document vs. the entire corpus — down-weighting common words and highlighting distinctive ones.
- **LSTM**: A recurrent architecture with cell state and gating mechanisms to retain long-term memory, solving the vanishing gradient problem of vanilla RNNs.
- **Attention**: Allows decoder models to directly attend to all encoder states, removing the information bottleneck of fixed-length context vectors.
- **Transformers**: Fully attention-based architecture enabling parallelism, global context, and scaling — the foundation of modern LLMs.
