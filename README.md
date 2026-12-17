# Persian Price Mention Classification

A Persian Natural Language Processing (NLP) project that classifies product reviews based on whether they mention the product's price.

This project implements a **Multinomial Naive Bayes classifier from scratch**, including text preprocessing, token frequency calculation, Laplace smoothing, and model evaluation using a stratified train-validation split.

## Course & Assignment

This project is an implementation of the practical Comment Mining exercise from the **Quera Advanced Machine Learning** course.

- **Platform:** [Quera](https://quera.org/)
- **Course:** [Advanced Machine Learning](https://quera.org/college/landpage/9516/advanced-machine-learning)
- **Problem:** Persian Comment Mining / Price Mention Classification

This is an independent educational implementation and is not an official Quera repository.

## Problem Description

The goal is to determine whether a Persian customer review contains any discussion about a product's price.

This is a binary text classification problem:

| Label | Description |
|---|---|
| `0` | The comment does not mention the product's price. |
| `1` | The comment mentions the product's price. |

The task is not sentiment analysis. A comment can express either a positive or negative opinion about the price and still belong to class `1`.

## Dataset

The dataset contains Persian product comments
provided as part of the Quera exercise.

| File | Samples | Columns |
|---|---:|---|
| `train.csv` | 40,000 | `comment`, `price_value` |
| `test.csv` | 8,000 | `comment` |

The dataset files are included in this repository as permitted for the exercise.

### Project Structure

```text
persian-price-mention-classifier/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── notebooks/
│   └── comment_mining.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Methodology

### 1. Persian Text Preprocessing

A custom preprocessing function is implemented to normalize Persian comments:

- Convert English characters to lowercase.
- Normalize Arabic and Persian character variations.
- Remove Arabic diacritics and Tatweel characters.
- Normalize Persian half-spaces.
- Replace English, Persian, and Arabic numerals with a shared `NUMBER` token.
- Remove punctuation and special characters.
- Normalize consecutive whitespace characters.
- Tokenize text using whitespace separation.

Stopword removal and stemming are not applied in this baseline implementation.

### 2. Multinomial Naive Bayes From Scratch

Instead of relying on Scikit-learn's prebuilt Naive Bayes classifier, the core classification logic is implemented manually.

The implementation includes:

- Class Prior Probability calculation.
- Token frequency counting for each class.
- Vocabulary construction.
- Multinomial word likelihood calculation.
- Laplace (Add-1) smoothing.
- Probability-based classification.

The conditional word probability is calculated as:

\[
P(w|C)=
\frac{Count(w,C)+1}
{TotalTokens(C)+|V|}
\]

Where:

- `Count(w, C)` is the frequency of a token in a specific class.
- `TotalTokens(C)` is the total number of tokens in that class.
- `|V|` is the size of the complete vocabulary.

### 3. Train / Validation Split

To evaluate generalization, the original training dataset is divided into two subsets:

| Subset | Samples | Percentage |
|---|---:|---:|
| Training | 32,000 | 80% |
| Validation | 8,000 | 20% |

The split uses:

- `train_test_split`
- `stratify=y`
- `random_state=42`

The vocabulary, class frequencies, and prior probabilities are calculated exclusively from the training subset during validation.

### 4. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Results

### Baseline Performance

| Metric | Score |
|---|---:|
| Training Accuracy | 88.80% |
| Validation Accuracy | 83.03% |

### Validation Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| No Price (0) | 0.86 | 0.81 | 0.83 |
| Price (1) | 0.80 | 0.86 | 0.83 |
| **Macro Average** | **0.83** | **0.83** | **0.83** |

### Confusion Matrix

```text
                 Predicted
                 0       1

Actual 0       3351     809
Actual 1        549    3291
```

The model achieves an 83.03% validation accuracy and an 85.70% recall for the positive class (`Price`).

### Final Training and Test Prediction

After completing validation, the model is refitted using all 40,000 labeled training samples.

Final vocabulary size:

```text
30,765 unique tokens
```

The model generates predictions for all 8,000 test samples.

Predicted label distribution:

| Class | Predictions |
|---|---:|
| Price (1) | 4,127 |
| No Price (0) | 3,873 |

Test accuracy is not reported because the ground-truth labels for the test dataset are not available.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn (data splitting and evaluation metrics)
- Regular Expressions
- Jupyter Notebook

The Naive Bayes classifier itself is implemented from scratch.

## Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/Pooriya1998/persian-price-mention-classifier.git

cd persian-price-mention-classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/comment_mining.ipynb
```

Execute the notebook cells sequentially.

The notebook automatically detects the project root and loads the dataset files from the `data/` directory.

## Current Limitations

This repository represents the initial baseline implementation.

Some potential improvements include:

- Log Probability to prevent numerical underflow.
- Threshold tuning based on business requirements.
- More comprehensive error analysis.
- Group-aware validation to reduce duplicate-text overlap.
- Further Persian text normalization.
- Modularizing the notebook into reusable Python modules.
- Automated testing and CI/CD integration.

## Version

**Target Release: v1.0.0**

This release establishes the initial implementation of Persian price mention classification using a manually implemented Multinomial Naive Bayes algorithm.

Future versions will focus on model optimization, evaluation improvements, and MLOps practices.

---

**Built as a hands-on Machine Learning and NLP learning project.**