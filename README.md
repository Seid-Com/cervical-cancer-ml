# Bridging the Translational Gap
## ML for Cervical Cancer Prediction — Systematic Review Research Prototype

> **Source paper:** Abdu, S.M., Yimer, S.M., & Khan, S. (2024). *Bridging the Translational Gap: A Systematic Review and Meta-analysis of Machine Learning for Cervical Cancer Prediction.*

---

## Overview

This repository contains interactive research prototypes built from a PRISMA 2020–compliant systematic review of 30 studies (2018–2024) evaluating machine learning models for cervical cancer prediction.

**Two formats are provided:**

| Format | Description |
|---|---|
| `artifacts/cervical-review/` | Streamlit web app — 9 interactive pages |
| `cervical_cancer_ml_review.ipynb` | Jupyter notebook — full analysis + ML code |

---

## Streamlit App — Pages

| Page | What it shows |
|---|---|
| Overview | PRISMA funnel, publication trends, key findings |
| Study Database | Filterable table of all 30 studies |
| Meta-Analysis | Forest plot, pooled AUC, sensitivity/specificity, meta-regression |
| Risk of Bias | PROBAST domain breakdown, per-study assessment |
| XAI & Interpretability | Adoption of SHAP, LIME, Grad-CAM across studies |
| Geographic Analysis | Country contributions, LMIC equity gap |
| Clinical Translation | Three Gaps Framework, CADP 7-layer pipeline |
| 🧬 Risk Predictor | XGBoost model with live SHAP waterfall explanation |
| ⚖️ Model Comparison | ROC curves, calibration plots, head-to-head metrics |

---

## Quick Start

### Option A — Streamlit App

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/cervical-cancer-ml-review.git
cd cervical-cancer-ml-review

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run artifacts/cervical-review/app.py
```

The app opens at `http://localhost:8501`.

### Option B — Jupyter Notebook

```bash
pip install -r requirements.txt
jupyter notebook cervical_cancer_ml_review.ipynb
```

Or open it directly in [Google Colab](https://colab.research.google.com/) — no local setup needed.

---

## Requirements

See `requirements.txt`. Core packages:

- `streamlit` — web app framework
- `plotly` — interactive charts
- `pandas` / `numpy` — data handling
- `xgboost` — gradient boosting model
- `shap` — explainability (SHapley Additive exPlanations)
- `scikit-learn` — SVM, Random Forest, calibration, cross-validation
- `scipy` — statistical utilities
- `matplotlib` / `seaborn` — static charts (notebook)

---

## Repository Structure

```
.
├── artifacts/
│   └── cervical-review/
│       └── app.py                  # Streamlit app (all 9 pages)
├── cervical_cancer_ml_review.ipynb # Jupyter notebook
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key Findings (from the systematic review)

| ML Paradigm | Pooled AUC | 95% CI | I² |
|---|---|---|---|
| CNNs (Deep Learning) | **0.95** | 0.93–0.97 | 64.2% |
| Ensemble methods | 0.93 | 0.90–0.95 | 71.5% |
| Classical ML | 0.86 | 0.83–0.89 | 69.8% |

**Three critical gaps limiting clinical translation:**
1. **Validation gap** — only 20% of studies had external validation; 0% prospective
2. **Generalizability gap** — domain shift causes 8–15% AUC drop across settings
3. **Trust gap** — 60% of studies used no XAI; only 6.7% involved clinicians

---

## ML Prototype (Risk Predictor)

The 🧬 Risk Predictor page trains an XGBoost model on a synthetic dataset representative of the [UCI Cervical Cancer Risk Factors dataset](https://archive.ics.uci.edu/ml/datasets/Cervical+cancer+%28Risk+Factors%29) (858 patients, 17 clinical features).

**This is a research prototype only — not for clinical use.**

Clinical features used:
- Age, number of sexual partners, age at first intercourse, number of pregnancies
- Smoking history (years, packs/year)
- Hormonal contraceptives and IUD (yes/no, duration)
- STD history (HPV, HIV, number of diagnoses)
- Prior CIN and HPV diagnoses

---

## Citation

If you use this code or notebook in your research, please cite:

```bibtex
@article{abdu2024cervical,
  title   = {Bridging the Translational Gap: A Systematic Review and Meta-analysis
             of Machine Learning for Cervical Cancer Prediction},
  author  = {Abdu, Seid Mehammed and Yimer, Sultan Mohammed and Khan, Shakir},
  year    = {2024},
  journal = {[Journal name]}
}
```

---

## License

MIT License. See `LICENSE` for details.

> **Disclaimer:** The ML models in this repository are trained on synthetic/representative data for research demonstration purposes only. They are not validated for clinical use and must not be used for medical decision-making.
