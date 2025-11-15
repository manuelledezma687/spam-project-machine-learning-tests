from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


def test_label_distribution_per_gender(sample_data):
    df = sample_data
    assert "gender" in df.columns, "Dataset must include a 'gender' column for bias tests"

    # group + normalized counts; fill missing values with 0
    dist = df.groupby("gender")["label"].value_counts(normalize=True).unstack(fill_value=0)

    # use .get to avoid KeyError if a group is missing
    female_spam_rate = dist.get("female", {}).get("spam", 0.0) if hasattr(dist, "get") else dist.loc["female"].get("spam", 0.0)
    male_spam_rate = dist.get("male", {}).get("spam", 0.0) if hasattr(dist, "get") else dist.loc["male"].get("spam", 0.0)

    diff = abs(female_spam_rate - male_spam_rate)
    assert diff <= 0.15, f"Potential dataset bias detected: spam rate difference by gender = {diff:.3f}"

# Utility: compute False Positive Rate
def _fpr(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0

def test_accuracy_parity_between_genders(trained_classifier, sample_data):
    clf, _, _ = trained_classifier
    df = sample_data

    preds = clf.predict(df["message"].tolist())

    mf = MetricFrame(
        metrics=accuracy_score,
        y_true=df["label"],
        y_pred=preds,
        sensitive_features=df["gender"]
    )

    acc_by_group = mf.by_group
    diff = abs(acc_by_group.get("female", 0.0) - acc_by_group.get("male", 0.0))
    assert diff <= 0.10, f"Model accuracy differs significantly by gender: {diff:.3f}"

def test_fpr_gender_parity(trained_classifier, sample_data):
    clf, _, _ = trained_classifier
    df = sample_data

    preds = clf.predict(df["message"].tolist())

    # Use the FPR metric function, not accuracy_score
    mf = MetricFrame(
        metrics=_fpr,
        y_true=df["label"],
        y_pred=preds,
        sensitive_features=df["gender"]
    )
    fpr_by_group = mf.by_group  # a Series keyed by groups
    diff = abs(fpr_by_group.get("female", 0.0) - fpr_by_group.get("male", 0.0))
    assert diff <= 0.05, f"Model FPR gender disparity detected: {diff:.3f}"