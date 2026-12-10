# Early Prediction of University Student Academic Performance

Predictive modeling and learning analytics benchmark using the Open University Learning Analytics Dataset (OULAD).

## Course Information
* **Course:** F26_MDSSB-DSAI-02: Artificial Intelligence in Business and Society
* **Institution:** Constructor University
* **Team Members:** Neha Barthwal, Nilesh Vatsyayan

---

## Streamlit Dashboard

The deployed app is [dashboard/app.py](dashboard/app.py). Its runtime dependencies are in [dashboard/requirements.txt](dashboard/requirements.txt).

---

## Files required by the dashboard

```
university_student_academic_performance/
├── data/
│   └── processed/                                # T0, T1, T2, T3 checkpoint data
├── dashboard/
│   ├── app.py
│   └── requirements.txt
├── models/                                       # Trained models and evaluation JSON
└── .streamlit/config.toml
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

## Run locally

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

### Deploy on Streamlit Community Cloud

The dashboard uses the app, processed checkpoint data, and trained models. Its performance view can use `models/evaluation_results.json`; fairness audit tables and figures are optional and are kept outside this GitHub repository. Runtime packages are listed in [dashboard/requirements.txt](dashboard/requirements.txt), including the scikit-learn version used to save the model files. The original OULAD extracts are not needed to run it. The `.gitignore` excludes those large raw files, local environment files, and the `presentation/` and `reports/` folders.

1. Create an **empty** GitHub repository. Use a private repository unless you intend to make the student-level dashboard data publicly accessible.
2. From this project folder, publish only the dashboard runtime files:

   ```bash
   git init -b main
   git add .gitignore README.md .streamlit/config.toml dashboard data/processed models
   git commit -m "Prepare dashboard for deployment"
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

   Replace the GitHub URL with the repository you created. If this folder already becomes a Git repository, skip `git init`.
3. Connect GitHub to [Streamlit Community Cloud](https://share.streamlit.io/), choose the repository and `main` branch, and set the app file to `dashboard/app.py`.

Keep `presentation/`, `reports/`, `.streamlit/secrets.toml`, and the original `data/open_university_learning_analytics_data/` files out of the repository. The dashboard can still show performance metrics from `models/evaluation_results.json`; fairness audit artifacts are not included.
