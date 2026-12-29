# Mortality Prediction in a Fatty Liver Disease Study

[![Tests](https://github.com/Pranay0702/nafld-mortality-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Pranay0702/nafld-mortality-prediction/actions/workflows/tests.yml)

An end-to-end machine learning project that predicts who died during a study of 17,549 people with and without non-alcoholic fatty liver disease (NAFLD). It covers data cleaning, model comparison, survival analysis, explainability, an interactive demo and automated tests.

**By Pranay Shakya** · Python, scikit-learn, XGBoost, statsmodels, Streamlit, pytest, GitHub Actions

**[▶ Try the live demo](https://nafld-mortality-prediction.streamlit.app/)** (it may take a moment to wake up)

[![Demo app](images/demo.png)](https://nafld-mortality-prediction.streamlit.app/)

## Highlights

- **ROC-AUC of 0.852** on held-out data (95% CI 0.825–0.877), with well-calibrated probabilities.
- **Found and fixed data leakage.** An early version reported a cross-validated F1 of 0.89 but scored only 0.35 on the test set, because SMOTE was applied before the folds were split.
- **Corrected the target.** The outcome column was first read as a liver disease diagnosis. The dataset's documentation showed that it records death.
- **Showed that SMOTE did not help.** It lowered ROC-AUC for every default model and distorted the predicted risks.
- **NAFLD patients had about a 48% higher risk of dying** at any given time than matched controls, with the other features held equal.

> **Not for medical use.** This is a learning project and must not be used for medical decisions.

## Contents

- [Quick start](#quick-start)
- [Results](#results)
- [How it works](#how-it-works)
- [Key findings](#key-findings)
- [Dataset](#dataset)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Future work](#future-work)

## Quick start

Requires Python 3.12. On macOS, XGBoost may also need `brew install libomp`.

```bash
git clone https://github.com/Pranay0702/nafld-mortality-prediction.git
cd nafld-mortality-prediction
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

For the notebook, training and tests, install `requirements-dev.txt` instead:

| Task | Command |
|---|---|
| Open the full analysis | `jupyter notebook nafld_mortality_analysis.ipynb` |
| Retrain the final model | `python -m nafld.train` |
| Run the tests | `python -m pytest` |

## Results

The final model is **XGBoost**, selected for the best cross-validated ROC-AUC (0.849). These are the tuned models' scores on the held-out test set of 3,510 people. Each uses a threshold chosen on training data only.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| KNN | 0.16 | 0.916 | 0.457 | 0.443 | 0.450 | 0.850 | 0.416 |
| Logistic Regression | 0.18 | 0.896 | 0.381 | 0.538 | 0.446 | 0.848 | 0.416 |
| Random Forest | 0.21 | 0.901 | 0.395 | 0.513 | 0.447 | 0.848 | 0.415 |
| **XGBoost (final)** | 0.21 | 0.909 | 0.424 | 0.484 | 0.452 | 0.852 | 0.425 |
| Baseline (always "alive") | – | 0.922 | 0.000 | 0.000 | 0.000 | 0.500 | 0.078 |

The final model's 95% confidence intervals are 0.825–0.877 for ROC-AUC, 0.425–0.540 for recall and 0.397–0.501 for F1. The four tuned models perform almost equally well. The baseline has the highest accuracy but never identifies a death, so accuracy is not a useful way to rank them.

![Confusion matrix for the final model](images/final_confusion_matrix.png)

### Who the model works for

| Test group | People | Deaths | Recall | Precision | ROC-AUC |
|---|---|---|---|---|---|
| Female | 1,879 | 123 | 0.472 | 0.409 | 0.860 |
| Male | 1,631 | 150 | 0.493 | 0.438 | 0.844 |
| Under 50 | 1,456 | 22 | 0.045 | 1.000 | 0.709 |
| 50 to 69 | 1,573 | 108 | 0.148 | 0.381 | 0.741 |
| 70 and over | 481 | 143 | 0.804 | 0.429 | 0.767 |

Performance is similar for women and men, but very different by age. The model finds 80% of deaths among people aged 70 and over, and only 1 of 22 among people under 50. Part of the overall ROC-AUC comes from separating older people from younger ones.

## How it works

### Overall workflow

```mermaid
flowchart TD
    A[Participant CSV<br/>18,011 rows] --> B[Remove duplicate participants<br/>17,549 rows]
    M[Medical events CSV] --> N[Keep diagnoses made<br/>by study entry]
    B --> C[Build 13 features<br/>known at study entry]
    N --> C
    C --> D{Stratified split}
    D -->|80%| E[Training set<br/>14,039 rows]
    D -->|20%| F[Test set<br/>3,510 rows]
    E --> G[Compare 4 default models]
    G --> H[Compare with and<br/>without SMOTE]
    H --> I[Tune each model<br/>with GridSearchCV]
    I --> J[Select final model<br/>by CV ROC-AUC]
    J --> K[Choose threshold on<br/>out-of-fold predictions]
    K --> L[Final evaluation]
    F --> L
    E --> S[Fit Cox<br/>survival model]
    S --> L
```

### Model pipeline

Every step is fitted on training data only. SMOTE is optional and never touches the data being predicted.

```mermaid
flowchart LR
    A[Fill missing BMI<br/>with median] --> B[Scale age<br/>and BMI] --> C{SMOTE on?}
    C -->|Yes| D[Balance classes<br/>with SMOTENC] --> E[Train model]
    C -->|No| E
```

### Avoiding data leakage

Applying SMOTE before cross-validation puts synthetic copies of validation patients into training, which inflates scores. This project applies it inside each fold.

```mermaid
flowchart TB
    subgraph W[Wrong: inflated scores]
        direction LR
        W1[Training data] --> W2[SMOTE] --> W3[Split into folds] --> W4[Validate on data<br/>related to training rows]
    end
    subgraph R[Used here: realistic scores]
        direction LR
        R1[Training data] --> R2[Split into folds] --> R3[SMOTE on the<br/>training folds only] --> R4[Validate on<br/>untouched real data]
    end
    W ~~~ R
```

### From probability to prediction

```mermaid
flowchart LR
    A[Age, sex, BMI, NAFLD status,<br/>medical history] --> B[XGBoost] --> C[Probability of death] --> D{0.21 or higher?}
    D -->|Yes| E[Predict: died]
    D -->|No| F[Predict: alive]
```

### Using only information known at study entry

Diagnoses made after study entry would leak the future into the model, so they are ignored.

```mermaid
flowchart LR
    A[Diagnoses on or<br/>before study entry] -->|Used as features| B((Study entry))
    B --> C[Follow-up period] --> D[Died or last<br/>known alive]
    C -.->|Later diagnoses ignored| X[Not used]
    D -->|Target| Y[status]
```

## Key findings

### Medical history improves every model

Cross-validated ROC-AUC with default settings and no SMOTE:

| Model | Age, BMI, sex, NAFLD | With medical history |
|---|---|---|
| KNN | 0.713 | 0.720 |
| Logistic Regression | 0.824 | 0.842 |
| Random Forest | 0.752 | 0.792 |
| XGBoost | 0.795 | 0.816 |

![Death rate with and without each characteristic](images/death_rates.png)

### Age matters most

SHAP values show how much each feature moves a person's predicted risk. Age dominates, while heart failure causes the largest increase of any diagnosis.

![SHAP values for the tuned XGBoost model](images/shap.png)

### NAFLD is linked to higher mortality

In the Cox model, NAFLD patients had a **48% higher** risk of dying at any given time than controls (hazard ratio 1.48, 95% CI 1.29–1.71), with the other features held equal. Heart failure had the largest hazard ratio of any diagnosis (2.42).

![Cox model hazard ratios](images/hazard_ratios.png)

![Kaplan-Meier survival curves](images/survival_curves.png)

On the test set, the Cox model ranked people about as well as the classifiers: its C-index was 0.842, against 0.843 for XGBoost.

### SMOTE did not improve the models

With default settings, SMOTE raised recall at the 0.5 threshold but lowered ROC-AUC for every model. Choosing a better threshold achieves a similar effect without synthetic data, and tuning selected no SMOTE for all four models.

![Effect of SMOTE on each model](images/smote_comparison.png)

SMOTE also distorts the probabilities. XGBoost's average predicted risk was 32.8% with SMOTE and 7.6% without; the actual death rate was 7.8%.

![Calibration with and without SMOTE](images/calibration.png)

### Tuning closed the gap between models

| Model | Default CV ROC-AUC | Tuned CV ROC-AUC | Best settings |
|---|---|---|---|
| KNN | 0.718 | 0.832 | `n_neighbors=201` |
| Logistic Regression | 0.837 | 0.842 | `C=0.1` |
| Random Forest | 0.768 | 0.843 | `max_features=4`, `min_samples_leaf=25` |
| XGBoost | 0.776 | 0.849 | `learning_rate=0.05`, `max_depth=3`, `n_estimators=200` |

Default models used SMOTE; tuned models did not.

![ROC-AUC before and after tuning](images/tuning_comparison.png)

<details>
<summary>Full comparison of the default models</summary>

![Default model comparison charts](images/model_comparison.png)

</details>

## Dataset

The data covers adults with NAFLD and matched controls. It comes from the R [`survival`](https://github.com/therneau/survival) package.

**`data/participants.csv`** is the `nafld1` table, with 462 duplicate rows that the notebook removes:

| Column | Meaning | Used as |
|---|---|---|
| `age` | Age at study entry | Feature |
| `male` | 0 = female, 1 = male | Feature |
| `bmi` | Body mass index (28% missing) | Feature |
| `id`, `case.id` | Participant ID, and ID of the matched NAFLD patient | `id` links the two files; neither is a feature |
| `status` | **0 = alive at last follow-up, 1 = died** | Target |
| `futime` | Days to death or last follow-up | Survival analysis only, never a feature |
| `weight`, `height` | Weight in kg, height in cm | Excluded: summarised by `bmi` |

**`data/medical_events.csv`** is the `nafld3` table of dated diagnoses:

| Column | Meaning |
|---|---|
| `id` | Participant ID |
| `days` | Days from study entry (negative = before entry) |
| `event` | Diagnosis, such as `diabetes`, `htn` (hypertension) or `nafld` |

These become 10 yes/no features: NAFLD, heart attack, atrial fibrillation, angina/ischemia, cardiac arrest, diabetes, dyslipidemia, heart failure, hypertension and stroke.

Only 7.8% of participants died, a ratio of about 12 to 1. The test set keeps these real proportions.

![Training class counts before and after SMOTE](images/class_balance.png)

![Age and BMI distributions by outcome](images/feature_histograms.png)

## Project structure

```text
├── app.py                           # Streamlit demo
├── nafld_mortality_analysis.ipynb   # Full analysis and model selection
├── nafld/
│   ├── data.py                      # Load data and build features
│   ├── train.py                     # Train, evaluate and save the final model
│   └── predict.py                   # Predict and explain one person's risk
├── data/                            # Participants and medical events
├── models/                          # Saved model and test metrics
├── tests/                           # Data, model and app tests
├── images/                          # README images
└── .github/workflows/tests.yml      # Runs the tests on every push to main
```

## Limitations

- **Weak for younger people:** the model misses most deaths among people under 70.
- **No usable lab results:** the study's lab table (`nafld2`) was left out because total cholesterol is identical to HDL, and systolic blood pressure to diastolic, in the published file.
- **Missing data:** 28% of BMI values are filled with the median, and "no record" of a condition is treated as not having it.
- **One study population:** the model has not been tested on people from anywhere else.
- **Reused test set:** it was viewed more than once during development, so small differences between models should be treated as noise.
- **Cox assumption not tested:** the model assumes each feature's effect stays constant over time.
- **Associations, not causes:** hazard ratios and SHAP values do not show what causes death.

## Future work

- Validate the model on a different population.
- Obtain correct lab results, such as cholesterol, blood pressure and liver enzymes.
- Test the Cox model's assumptions, and try a random survival forest.
- Predict risk within a fixed period, such as 5 years.

## Reference

Allen AM, Therneau TM, Larson JJ, Coward A, Somers VK, Kamath PS. *Nonalcoholic Fatty Liver Disease Incidence and Impact on Metabolic Burden and Death: A 20 Year Community Study.* Hepatology. 2018;67:1726–1736.
