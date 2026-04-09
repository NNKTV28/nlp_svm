import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


DATA_PATH = "../data/raw/url_spam.csv"
MODEL_PATH = "../models/svm_spam_detector.pkl"
VECTORIZER_PATH = "../models/tfidf_vectorizer.pkl"


lemmatizer = WordNetLemmatizer()
englishStopwords = set(stopwords.words("english"))


def tokenizeUrl(url):
    url = url.lower()
    url = re.sub(r"https?://", "", url)
    url = re.sub(r"www\.", "", url)
    tokens = re.split(r"[\./\-_?&=#+@%:,;!~()\[\]{}|\\]", url)
    tokens = [token.strip() for token in tokens if len(token.strip()) > 1]
    tokens = [token for token in tokens if token not in englishStopwords]
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return " ".join(tokens)


def loadAndPreprocess(dataPath):
    dataframe = pd.read_csv(dataPath)
    dataframe["processed_url"] = dataframe["url"].apply(tokenizeUrl)
    dataframe["is_spam_int"] = dataframe["is_spam"].astype(int)
    return dataframe


if __name__ == "__main__":
    dataframe = loadAndPreprocess(DATA_PATH)

    independentTrain, independentTest, targetTrain, targetTest = train_test_split(
        dataframe["processed_url"], dataframe["is_spam_int"],
        test_size=0.2, random_state=42, stratify=dataframe["is_spam_int"]
    )

    tfidfVectorizer = TfidfVectorizer(max_features=5000)
    trainFeatures = tfidfVectorizer.fit_transform(independentTrain)
    testFeatures = tfidfVectorizer.transform(independentTest)

    parameterGrid = {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"], "gamma": ["scale", "auto"]}
    gridSearch = GridSearchCV(
        SVC(random_state=42, probability=True),
        parameterGrid, cv=5, scoring="roc_auc", n_jobs=-1
    )
    gridSearch.fit(trainFeatures, targetTrain)

    bestModel = gridSearch.best_estimator_
    predictions = bestModel.predict(testFeatures)
    probabilities = bestModel.predict_proba(testFeatures)[:, 1]

    print(f"Best params: {gridSearch.best_params_}")
    print(f"Accuracy: {accuracy_score(targetTest, predictions):.4f}")
    print(f"AUC-ROC:  {roc_auc_score(targetTest, probabilities):.4f}")
    print(classification_report(targetTest, predictions, target_names=["Not Spam", "Spam"]))

    joblib.dump(bestModel, MODEL_PATH)
    joblib.dump(tfidfVectorizer, VECTORIZER_PATH)
    print(f"Model saved to {MODEL_PATH}")
