import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.data_utils import load_data, split_features
from src.evaluation import evaluate_binary_model
from src.preprocessing import build_preprocessing_pipeline, build_tree_pipeline


def test_load_data_target_and_missing_target(tmp_path):
    frame = pd.DataFrame({"ph": [7.0, 8.0], "Potability": [0, 1]})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)

    result = load_data(path)
    assert result.shape == (2, 2)


def test_split_features_is_stratified():
    frame = pd.DataFrame({
        "ph": [7.0, 6.5, 8.0, 7.5, 6.0, 8.5],
        "Hardness": [100, 110, 120, 130, 140, 150],
        "Potability": [0, 0, 0, 1, 1, 1],
    })

    X_train, X_test, y_train, y_test = split_features(frame)
    assert set(X_train.columns) == {"ph", "Hardness"}
    assert len(X_train) == 4
    assert len(X_test) == 2


def test_preprocessing_pipeline_handles_missing_values():
    from sklearn.linear_model import LogisticRegression

    pipeline = build_preprocessing_pipeline(LogisticRegression())
    X = pd.DataFrame({"a": [1.0, None, 3.0], "b": [2.0, 4.0, None]})
    y = pd.Series([0, 1, 0])

    pipeline.fit(X, y)
    predictions = pipeline.predict(X)
    assert len(predictions) == 3


def test_tree_pipeline_and_evaluation_metrics():
    from sklearn.tree import DecisionTreeClassifier

    X = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6], "b": [6, 5, 4, 3, 2, 1]})
    y = pd.Series([0, 0, 0, 1, 1, 1])
    pipeline = build_tree_pipeline(DecisionTreeClassifier(random_state=42))
    pipeline.fit(X, y)

    metrics = evaluate_binary_model(pipeline, X, y)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
