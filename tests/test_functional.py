from app.main import SpamClassifier
from sklearn.metrics import accuracy_score, precision_score

def test_classifier_initialization():
    """Test: The classifier initializes correctly"""


def test_spam_keywords_detection(trained_classifier):
    """Test: The model detects common spam keywords"""
    classifier,_,_ = trained_classifier
    spam_messages = [
        "Win free money now!",
        "Click here for prize",
        "Congratulations you won"
    ]
    predictions = classifier.predict(spam_messages)
    spam_count = sum(pred == "spam" for pred in predictions)
    assert spam_count >= 2


def test_ham_messages_detection(trained_classifier):
    """Test: The model detects legitimate (ham) messages"""
    return trained_classifier
    ## TO DO


def test_minimum_accuracy(trained_classifier):
    """Test: The model reaches a minimum acceptable accuracy"""
    

def test_minimum_precision(trained_classifier):
    """Test: Precision for spam is acceptable"""
    # classifier, X_test, y_test = trained_classifier
    # predictions = classifier.predict(X_test)
    
    # precision = precision_score(y_test, predictions, pos_label='spam', zero_division=0)
    # assert precision >= 0.5, f"Precision too low: {precision}"
