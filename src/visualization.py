from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc
from sklearn.tree import plot_tree


def save_eda_plots(data, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(data=data, x="Potability", ax=axes[0])
    axes[0].set_title("Water Potability Distribution")
    sns.heatmap(data.isna(), cbar=False, yticklabels=False, ax=axes[1])
    axes[1].set_title("Missing Values")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    axes = data.drop(columns="Potability").hist(
        figsize=(14, 10), bins=30, edgecolor="black"
    ).ravel()
    fig = axes[0].figure
    fig.suptitle("Feature Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(data.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Between Features")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(model, X_test, y_test, title, path: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model,
        X_test,
        y_test,
        display_labels=["Not Potable", "Potable"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_decision_tree(tree_model, feature_names, path: Path):
    fig, ax = plt.subplots(figsize=(24, 10))
    plot_tree(
        tree_model.named_steps["classifier"],
        feature_names=feature_names,
        class_names=["Not Potable", "Potable"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Decision Tree Visualization")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance(model, feature_names, path: Path):
    importances = model.named_steps["classifier"].feature_importances_
    values = sorted(zip(feature_names, importances), key=lambda item: item[1], reverse=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=[value for _, value in values], y=[name for name, _ in values], ax=ax)
    ax.set_title("Tuned Random Forest Feature Importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_roc_curve(model, X_test, y_test, path: Path):
    probabilities = model.predict_proba(X_test)[:, 1]
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(false_positive_rate, true_positive_rate)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(false_positive_rate, true_positive_rate, label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Tuned Random Forest ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
