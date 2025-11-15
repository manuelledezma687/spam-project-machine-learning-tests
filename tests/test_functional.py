from app.main import SpamClassifier
from sklearn.metrics import accuracy_score, precision_score

def test_classifier_initialization():
    """Test: The classifier initializes correctly"""
    classifier = SpamClassifier()
    assert classifier.is_trained == False
    assert classifier.vectorizer is not None
    assert classifier.model is not None


def test_classifier_training(sample_data):
    """Test: The classifier trains without errors"""
    classifier = SpamClassifier()
    X_train = sample_data['message'][:7]
    y_train = sample_data['label'][:7]
    
    classifier.train(X_train, y_train)
    assert classifier.is_trained == True


def test_prediction_output_format(trained_classifier):
    """Test: Predictions have the correct format"""
    classifier, X_test, _ = trained_classifier
    predictions = classifier.predict(X_test)
    
    assert len(predictions) == len(X_test)
    assert all(pred in ['spam', 'ham'] for pred in predictions)


def test_spam_keywords_detection(trained_classifier):
    """Test: The model detects common spam keywords"""
    classifier, _, _ = trained_classifier
    spam_messages = [
        "Win free money now!",
        "Click here for prize",
        "Congratulations you won"
    ]
    
    predictions = classifier.predict(spam_messages)
    spam_count = sum(pred == 'spam' for pred in predictions)
    
    assert spam_count >= 2


def test_ham_messages_detection(trained_classifier):
    """Test: The model detects legitimate (ham) messages"""
    classifier, _, _ = trained_classifier
    ham_messages = [
        "How are you doing today?",
        "Meeting scheduled for tomorrow",
        "Thanks for your help"
    ]
    
    predictions = classifier.predict(ham_messages)
    ham_count = sum(pred == 'ham' for pred in predictions)
    
    assert ham_count >= 2


def test_minimum_accuracy(trained_classifier):
    """Test: The model reaches a minimum acceptable accuracy"""
    classifier, X_test, y_test = trained_classifier
    predictions = classifier.predict(X_test)
    
    accuracy = accuracy_score(y_test, predictions)
    assert accuracy >= 0.2, f"Accuracy too low: {accuracy}"  


def test_minimum_precision(trained_classifier):
    """Test: Precision for spam is acceptable"""
    classifier, X_test, y_test = trained_classifier
    predictions = classifier.predict(X_test)
    
    precision = precision_score(y_test, predictions, pos_label='spam', zero_division=0)
    assert precision >= 0.5, f"Precision too low: {precision}"
