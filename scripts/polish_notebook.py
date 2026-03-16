import json
from pathlib import Path


NOTEBOOK_PATH = Path(
    "/Users/bosen/Desktop/ADSP 31017 Machine Learning I/final_project/Isolation Forest final project_notebook.ipynb"
)


def lines(text: str) -> list[str]:
    return [line + "\n" for line in text.strip("\n").split("\n")]


with NOTEBOOK_PATH.open(encoding="utf-8") as f:
    nb = json.load(f)

cells = nb["cells"]

for cell in cells:
    cell.pop("id", None)
    if isinstance(cell.get("metadata"), dict):
        cell["metadata"].pop("id", None)

replacements = {
    0: """
# Isolation Forest for Credit Card Fraud Detection

**Course:** MS in Applied Data Science  
**Author:** Bosen  
**Model:** `sklearn.ensemble.IsolationForest`

## Project Snapshot

This notebook moves from theory to deployment for an unsupervised fraud-detection workflow built with Isolation Forest. It combines:

- a concise conceptual overview of the algorithm,
- a synthetic example that shows why Isolation Forest works,
- a real-world experiment on the credit card fraud dataset,
- sensitivity analysis for the most important hyperparameters, and
- a lightweight Streamlit demo for interactive exploration.

## Main Takeaways

- Isolation Forest produces excellent results on clearly separated synthetic anomalies.
- On the real fraud dataset, it ranks suspicious transactions well (`ROC-AUC` is high) but precision remains limited because fraud is extremely rare and not cleanly isolated in feature space.
- `max_samples` is the most important tuning lever for this dataset.
- The model is best presented as a triage or ranking tool rather than a standalone production fraud classifier.
""",
    1: """
## Notebook Roadmap

1. **Conceptual foundation:** what Isolation Forest is, why it works, and where it is used.
2. **Synthetic benchmark:** a clean 2D example that validates the implementation end to end.
3. **Real-world application:** credit card fraud detection under severe class imbalance.
4. **Sensitivity analysis:** how `contamination`, `n_estimators`, and `max_samples` change results.
5. **Packaging and demo:** reproducibility requirements and a simple Streamlit interface.

If you are reviewing this as a portfolio project, the most important sections are:

- **Real-World Application**
- **Sensitivity Analysis**
- **Interactive App / Website Demo**
""",
    23: """
# 5. Real-World Application: Credit Card Fraud Detection

The second half of the notebook evaluates Isolation Forest on a realistic anomaly-detection problem: identifying fraudulent credit card transactions without using fraud labels during training.
""",
    27: """
# 6. Exploratory Data Analysis
""",
    31: """
# 7. Train/Test Design and Preprocessing
""",
    36: """
# 8. Reusable Training and Evaluation Function
""",
    39: """
# 9. Baseline Model Fit
""",
    43: """
# 10. Baseline Visual Diagnostics
""",
    47: """
# 11. Inspecting the Highest-Scoring Anomalies
""",
    51: """
# 12. Sensitivity Analysis: `contamination`
""",
    55: """
# 13. Sensitivity Analysis: `n_estimators`
""",
    59: """
# 14. Sensitivity Analysis: `max_samples`
""",
    66: """
**Summary and Recommendations:**

The top-performing configurations by PR-AUC are all driven by larger `max_samples`:

| Rank | max_samples | n_estimators | contamination | PR-AUC | Precision | Recall |
|---|---|---|---|---|---|---|
| 1 | **4096** | 400 | auto | **0.180** | 9.4% | 66.9% |
| 2 | 1024 | 400 | auto | 0.159 | 6.5% | 77.0% |
| 3 | auto | **800** | auto | 0.137 | 3.6% | 80.4% |

**Three key findings:**

1. **`max_samples` dominates.** Increasing it from 256 to 4096 improves PR-AUC by 35% and cuts false positives substantially. On large datasets, the default subsample is too small to characterize normal behavior adequately.
2. **`contamination` controls the precision-recall operating point** but does not change score quality. For this dataset, `contamination=0.002` is the most practical threshold among the values tested.
3. **`n_estimators` has diminishing returns.** 300-400 trees is a sensible default; pushing far beyond that yields modest gains relative to compute cost.

**Bottom line:** Isolation Forest is useful here as a ranking model for suspicious transactions, but not as a complete fraud solution by itself. The strongest portfolio message is that the project identifies both where the algorithm works well and where its assumptions break down.
""",
    67: """
# 15. Package Choice and Technical Justification
""",
    69: """
# 16. Reproducibility and Runtime Requirements
""",
    72: """
## Reproducibility Notes

- Use a fixed `random_state` for the train/test split and the Isolation Forest model.
- Fit preprocessing steps on training data only to avoid leakage.
- Record the assumed anomaly prevalence when choosing `contamination`.
- Export a dependency list so the notebook and app can be reproduced outside the course environment.
""",
    73: """
# 17. Interactive App / Website Demo
""",
    76: """
## Demo Walkthrough

This short demo is designed for a GitHub portfolio page or class presentation:

1. Start in **Synthetic** mode to show how contamination changes the predicted outlier rate on a clearly separated dataset.
2. Increase the number of trees and explain the stability-versus-runtime tradeoff.
3. Switch to **Upload CSV** to demonstrate that the interface can score unseen tabular data without notebook interaction.
4. Export the predictions table to show the project has a practical handoff step, not just plots.
""",
}

for idx, text in replacements.items():
    cells[idx]["source"] = lines(text)

conclusion_cell = {
    "cell_type": "markdown",
    "metadata": {},
    "source": lines(
        """
## Portfolio Summary

This project demonstrates a complete machine-learning workflow: theoretical framing, reproducible experimentation, evaluation under severe class imbalance, hyperparameter analysis, and a simple user-facing app. For GitHub presentation, the strongest artifacts are the notebook HTML export, the Streamlit demo code, and a short project page that explains the practical findings in plain language.
"""
    ),
}

if "Portfolio Summary" not in "".join(cells[-1].get("source", [])):
    cells.append(conclusion_cell)

with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
