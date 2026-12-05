"""Melatih model Linear SVM (terkalibrasi) dan menyimpannya ke model/model.joblib"""
import re, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

def clean(t):
    t = t.lower()
    t = re.sub(r'http\S+', ' ', t)
    t = re.sub(r'[^a-z\s]', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

if __name__ == '__main__':
    df = pd.read_csv('data/news.csv').drop(columns=['Unnamed: 0']).drop_duplicates('text')
    X = (df.title + ' ' + df.text).map(clean)
    y = (df.label == 'FAKE').astype(int)
    model = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', max_features=30000, ngram_range=(1, 2),
                                  min_df=3, max_df=.9, sublinear_tf=True)),
        ('clf', CalibratedClassifierCV(LinearSVC(C=1), cv=5)),
    ])
    model.fit(X, y)
    joblib.dump(model, 'model/model.joblib', compress=3)
    print('Model tersimpan: model/model.joblib')
