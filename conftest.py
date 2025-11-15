import pytest
import pandas as pd
from app.main import SpamClassifier
from sklearn.model_selection import train_test_split


@pytest.fixture
def sample_data():
    """Fixture with sample data for testing"""
    data = pd.read_csv("spam.csv")
    return data


@pytest.fixture
def trained_classifier(sample_data):
    """Fixture with a pre-trained classifier"""
    X_train, X_test, y_train, y_test = train_test_split(
        sample_data['message'], 
        sample_data['label'], 
        test_size=0.3, 
        random_state=42
    )
    
    classifier = SpamClassifier()
    classifier.train(X_train, y_train)
    return classifier, X_test, y_test
