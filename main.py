import json
from pathlib import Path

import joblib
from sklearn.model_selection import GridSearchCV

from src.data_utils import load_data, split_features
from src.evaluation import evaluate_binary_model
from src.models import build_baseline_models, build_random_forest_grid
from src.preprocessing import build_preprocessing_pipeline, build_tree_pipeline
from src.visualization import (
    save_confusion_matrix,
    save_decision_tree,
    save_eda_plots,
    save_feature_importance,
    save_roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "water_potability.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = OUTPUT_DIR / "models"


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data(DATA_PATH)
    save_eda_plots(data, PLOT_DIR)

    X_train, X_test, y_train, y_test = split_features(data)

    print("Dataset shape:", data.shape)
    print("Missing values:")
    print(data.isna().sum())

    all_results = {}
    fitted_models = {}

    for name, model in build_baseline_models().items():
        if name == "Random Forest":
            pipeline = build_tree_pipeline(model)
        else:
            pipeline = build_preprocessing_pipeline(model)

        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        all_results[name] = evaluate_binary_model(pipeline, X_test, y_test)

        if name != "Logistic Regression":
            save_confusion_matrix(
                pipeline,
                X_test,
                y_test,
                f"{name} Confusion Matrix",
                PLOT_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png",
            )

        print(f"\n{name} classification report:")
        print(all_results[name].pop("classification_report"))

    estimator, parameter_grid = build_random_forest_grid()
    tuned_pipeline = build_preprocessing_pipeline(estimator)
    grid_search = GridSearchCV(
        estimator=tuned_pipeline,
        param_grid=parameter_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        return_train_score=True,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    tuned_results = evaluate_binary_model(best_model, X_test, y_test)
    tuned_report = tuned_results.pop("classification_report")

    print("\nBest Random Forest parameters:", grid_search.best_params_)
    print("Best cross-validation accuracy:", round(grid_search.best_score_, 4))
    print("\nTuned Random Forest classification report:")
    print(tuned_report)

    save_confusion_matrix(
        best_model,
        X_test,
        y_test,
        "Tuned Random Forest Confusion Matrix",
        PLOT_DIR / "tuned_random_forest_confusion_matrix.png",
    )
    save_decision_tree(
        fitted_models["Decision Tree"],
        X_train.columns,
        PLOT_DIR / "decision_tree.png",
    )
    save_feature_importance(
        best_model,
        X_train.columns,
        PLOT_DIR / "feature_importance.png",
    )
    save_roc_curve(
        best_model,
        X_test,
        y_test,
        PLOT_DIR / "roc_curve.png",
    )

    all_results["Tuned Random Forest"] = tuned_results

    serializable_results = {
        name: {
            metric: value
            for metric, value in metrics.items()
        }
        for name, metrics in all_results.items()
    }
    serializable_results["Tuning"] = {
        "best_parameters": grid_search.best_params_,
        "best_cross_validation_accuracy": grid_search.best_score_,
        "cross_validation_folds": 5,
    }

    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(serializable_results, file, indent=2)

    joblib.dump(best_model, MODEL_DIR / "random_forest.joblib")

    print("\nSaved metrics to:", OUTPUT_DIR / "metrics.json")
    print("Saved tuned model to:", MODEL_DIR / "random_forest.joblib")


if __name__ == "__main__":
    main()
