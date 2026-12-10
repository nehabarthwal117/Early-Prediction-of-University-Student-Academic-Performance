# Early Prediction of University Student Academic Performance

Predictive modeling and learning analytics benchmark using the Open University Learning Analytics Dataset (OULAD).

## Course Information
* **Course:** F26_MDSSB-DSAI-02: Artificial Intelligence in Business and Society
* **Institution:** Constructor University
* **Team Members:** Neha Barthwal, Nilesh Vatsyayan

---

## Deliverables & Documentation
* 📄 **Comprehensive Academic Report:** [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md)
* 📋 **Revised Project Proposal:** [PROJECT_PROPOSAL_REVISED.md](PROJECT_PROPOSAL_REVISED.md)
* 🗺️ **End-to-End System Flowchart:** [FLOWCHART.md](FLOWCHART.md)
* 🗺️ **End-to-End System Flowchart:** [FLOWCHART.md](FLOWCHART.md) | [FLOWCHART.pdf](FLOWCHART.pdf) | [FLOWCHART.jpg](FLOWCHART.jpg)
* 📊 **PowerPoint Presentation Deck:** [presentation/academic_performance_early_prediction.pptx](presentation/academic_performance_early_prediction.pptx)
* 🗣️ **Word-for-Word Spoken Script:** [presentation/PRESENTATION_SCRIPT.md](presentation/PRESENTATION_SCRIPT.md)
* 🖥️ **Dashboard Detailed Guide:** [DASHBOARD_EXPLANATION.md](DASHBOARD_EXPLANATION.md)
* 📓 **Jupyter Pipeline Walkthrough:** [notebooks/01_full_pipeline_walkthrough.ipynb](notebooks/01_full_pipeline_walkthrough.ipynb)
* 💡 **Interactive Decision-Support Dashboard:** [dashboard/app.py](dashboard/app.py)

---

## Project Architecture
```
university_student_academic_performance/
├── data/
│   ├── open_university_learning_analytics_data/  # Raw OULAD CSV files (10.6M clicks)
│   └── processed/                                # Point-in-time cutoff datasets (T0, T1, T2, T3)
├── src/
│   ├── data/
│   │   └── loader.py                             # Relational schema ingestion & typing
│   ├── features/
│   │   └── build_features.py                     # Point-in-time temporal cutoff extractor
│   ├── models/
│   │   └── train_evaluate.py                     # GroupKFold & prospective 2014 benchmark
│   └── evaluation/
│       └── xai_fairness.py                       # SHAP importance & algorithmic fairness audit
├── dashboard/
│   └── app.py                                    # Streamlit academic advisor decision tool
├── notebooks/
│   └── 01_full_pipeline_walkthrough.ipynb        # Interactive step-by-step notebook
├── models/                                       # Trained joblib model artifacts (T0 to T3)
├── reports/
│   ├── figures/                                  # High-resolution charts (ROC-AUC progression, fairness)
│   └── tables/                                   # Full metric comparison & subgroup audit tables
├── requirements.txt                              # Environment dependencies
├── FINAL_PROJECT_REPORT.md                       # Complete research paper
└── PROJECT_PROPOSAL_REVISED.md                   # Formal updated research proposal
```

---

## Key Experimental Findings

1. **Temporal Horizon Progression (Out-of-Time Test Set: 2014 Presentations):**
   * **$T_0$ (Day 0 / Pre-Course):** ROC-AUC: **0.630** | At-Risk Recall: **55.4%** (Demographics plateau)
   * **$T_1$ (Day 30 / Week 4):** ROC-AUC: **0.766** (+0.13 gain) | At-Risk Recall: **70.0%** (Optimal early intervention window)
   * **$T_2$ (Day 60 / Week 8):** ROC-AUC: **0.816** | At-Risk Recall: **73.2%** (Formative assessment signal)
   * **$T_3$ (Day 90 / Week 13):** ROC-AUC: **0.840** | At-Risk Recall: **77.2%** (Midterm confirmation)

2. **Leakage Prevention:**
   * 5-Fold `GroupKFold` grouped strictly by `id_student` isolates 3,808 repeated enrollments, preventing cross-fold student habit contamination.
   * Out-of-time temporal cohort testing (train on 2013 cohorts, prospectively test on 2014 cohorts).

3. **Algorithmic Fairness Audit:**
   * **Equal Opportunity Recall:** Achieves **80.5% recall** on students from the lowest socioeconomic deprivation band (`0-10%`), preventing underserved students from falling through cracks.
   * **False Positive Asymmetry:** Disadvantaged students experience more than double the False Positive Rate (**26.8% vs. 12.0%**) compared to affluent peers, highlighting the critical necessity of non-punitive, supportive advisor interventions.

---

## How to Run

### 1. Setup Environment
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Temporal Feature Stores (T0 to T3)
```bash
python -m src.features.build_features
```

### 3. Run Leakage-Free Model Training & Baselines
```bash
python -m src.models.train_evaluate
```

### 4. Run Explainability (XAI) & Fairness Audits
```bash
python -m src.evaluation.xai_fairness
```

### 5. Launch the Interactive Advisor Dashboard
```bash
streamlit run dashboard/app.py
```

### Deploy on Streamlit Community Cloud

The dashboard uses the app, processed checkpoint data, and trained models. Evaluation tables and figures under `reports/` are optional; they are not present in this checkout, so those panels will be empty until those files are added. Runtime packages are listed in [dashboard/requirements.txt](dashboard/requirements.txt), including the scikit-learn version used to save the model files. The original OULAD extracts are not needed to run it. The `.gitignore` excludes those large raw files and local environment files.

1. Create an **empty** GitHub repository. Use a private repository unless you intend to make the student-level dashboard data publicly accessible.
2. From this project folder, publish only the dashboard runtime files:

   ```bash
   git init -b main
   git add .gitignore README.md requirements.txt .streamlit/config.toml dashboard data/processed models
   git commit -m "Prepare dashboard for deployment"
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

   Replace the GitHub URL with the repository you created. If this folder already becomes a Git repository, skip `git init`.
3. Connect GitHub to [Streamlit Community Cloud](https://share.streamlit.io/), choose the repository and `main` branch, and set the app file to `dashboard/app.py`.

Keep `.streamlit/secrets.toml` and the original `data/open_university_learning_analytics_data/` files out of the repository.
