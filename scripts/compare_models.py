# scripts/compare_models.py
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results")

FILES = [
    RESULTS_DIR / "svm_metrics.json",
    RESULTS_DIR / "logreg_metrics.json",
    RESULTS_DIR / "camembert_metrics.json",
]


def main():
    rows = []
    for path in FILES:
        with open(path, "r", encoding="utf-8") as f:
            rows.append(json.load(f))

    df = pd.DataFrame(rows)
    print(df[["model", "accuracy", "macro_f1", "weighted_f1", "FR_f1", "NFR_f1"]])

    # figure 1 : accuracy + macro_f1 + weighted_f1
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax0 = axes[0]
    x = np.arange(len(df))
    width = 0.25

    b1 = ax0.bar(x - width, df["accuracy"], width, label="accuracy")
    b2 = ax0.bar(x, df["macro_f1"], width, label="macro_f1")
    b3 = ax0.bar(x + width, df["weighted_f1"], width, label="weighted_f1")

    ax0.set_title("Global comparison")
    ax0.set_ylim(0, 1)
    ax0.set_xticks(x)
    ax0.set_xticklabels(df["model"])
    ax0.legend()

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax0.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.02,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9
            )

    # figure 2 : F1 par classe
    ax1 = axes[1]
    width2 = 0.35
    b4 = ax1.bar(x - width2/2, df["FR_f1"], width2, label="FR_f1")
    b5 = ax1.bar(x + width2/2, df["NFR_f1"], width2, label="NFR_f1")

    ax1.set_title("F1 by class")
    ax1.set_ylim(0, 1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df["model"])
    ax1.legend()

    for bars in [b4, b5]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.02,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=9
            )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "compare_models.png", dpi=300, bbox_inches="tight")
    plt.show()

    df.to_csv(RESULTS_DIR / "models_comparison.csv", index=False, encoding="utf-8")

    print("\n✅ Saved:")
    print(" - results/compare_models.png")
    print(" - results/models_comparison.csv")


if __name__ == "__main__":
    main()

