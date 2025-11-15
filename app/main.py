import pytest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


class SpamClassifier:
    """Wrapper for spam classifier to facilitate testing"""
    
    def __init__(self):
        self.vectorizer = CountVectorizer()
        self.model = MultinomialNB()
        self.is_trained = False
    
    def train(self, X_train, y_train):
        X_train_counts = self.vectorizer.fit_transform(X_train)
        self.model.fit(X_train_counts, y_train)
        self.is_trained = True
    
    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        X_counts = self.vectorizer.transform(X)
        return self.model.predict(X_counts)
    
    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        X_counts = self.vectorizer.transform(X)
        return self.model.predict_proba(X_counts)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])