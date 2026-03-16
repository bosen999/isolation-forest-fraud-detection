# Isolation Forest for Credit Card Fraud Detection

This project turns a course final into a portfolio-ready machine learning case study. It explains the theory behind Isolation Forest, validates the method on synthetic anomalies, applies it to the highly imbalanced credit card fraud dataset, and packages the results in a lightweight Streamlit demo.

## Project Highlights

- Clear notebook narrative from theory to deployment
- Real-world fraud experiment with ROC-AUC, PR-AUC, and threshold analysis
- Hyperparameter sensitivity study for `contamination`, `n_estimators`, and `max_samples`
- Interactive Streamlit app for synthetic data or uploaded CSV files
- Static `docs/` page prepared for GitHub Pages

## Files

- `Isolation Forest final project_notebook.ipynb`: main notebook
- `Isolation Forest final project_notebook.html`: exported notebook
- `streamlit_app.py`: interactive demo
- `requirements_part3.txt`: minimal dependencies
- `docs/index.html`: GitHub Pages landing page

## Local Run

Install dependencies:

```bash
pip install -r requirements_part3.txt
```

Run the Streamlit demo:

```bash
streamlit run streamlit_app.py
```

## GitHub Pages Note

GitHub Pages can host the static project page and notebook HTML export, but it cannot run the Streamlit app itself. The usual portfolio setup is:

1. Put this project in a GitHub repository.
2. Enable GitHub Pages from the `docs/` folder.
3. Keep the Streamlit app in the repo as source code and link to it from the page.
4. If you want a live app, deploy `streamlit_app.py` separately on Streamlit Community Cloud and link that URL from the GitHub page.
