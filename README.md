# Spam Link Detection System — NLP with SVM

Detect whether a URL is spam or not using NLP text preprocessing and Support Vector Machine classification.

## Dataset

2,999 URLs labeled as spam (696) or not spam (2,303).

## Preprocessing

1. Remove protocol (`https://`) and `www.`
2. Tokenize by punctuation marks (`.`, `/`, `-`, `_`, `?`, `&`, etc.)
3. Remove stopwords and short tokens
4. Lemmatize tokens
5. TF-IDF vectorization (max 5,000 features)

## Results

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Default SVM (RBF) | 95.67% | 0.9763 |
| Optimized SVM (GridSearchCV) | 95.67% | 0.9763 |

Best parameters: C=1, kernel=rbf, gamma=scale

## Project Structure

```
├── data/raw/url_spam.csv
├── models/svm_spam_detector.pkl
├── models/tfidf_vectorizer.pkl
├── src/explore.ipynb
├── src/app.py
└── README.md
```
