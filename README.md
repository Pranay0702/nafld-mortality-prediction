# Mortality Prediction in a Fatty Liver Disease Study

A machine learning project that predicts whether a participant in a non-alcoholic fatty liver disease (NAFLD) study died during follow-up. It compares KNN, Logistic Regression, Random Forest and XGBoost on a heavily imbalanced dataset.

Coursework for CU6051NI – Artificial Intelligence, by Pranay Shakya.

> **Coursework only.** This model must not be used for medical decisions.

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Key findings](#key-findings)
- [Dataset](#dataset)
- [Run it](#run-it)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Future work](#future-work)

## Results

The final model is **XGBoost**, selected for the best cross-validated ROC-AUC (0.828). These are the tuned models' scores on the held-out test set of 3,510 people. Each uses a threshold chosen on training data only.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| KNN | 0.16 | 0.883 | 0.333 | 0.502 | 0.400 | 0.840 | 0.370 |
| Logistic Regression | 0.24 | 0.906 | 0.401 | 0.421 | 0.411 | 0.834 | 0.372 |
| Random Forest | 0.18 | 0.883 | 0.328 | 0.487 | 0.392 | 0.833 | 0.364 |
| **XGBoost (final)** | 0.21 | 0.906 | 0.402 | 0.429 | 0.415 | 0.835 | 0.372 |
| Baseline (always "alive") | – | 0.922 | 0.000 | 0.000 | 0.000 | 0.500 | 0.078 |

The four tuned models perform almost equally well. The baseline has the highest accuracy but never identifies a death, so accuracy is not a useful way to rank them.

![Confusion matrix for the final model](images/final_confusion_matrix.png)

## How it works

### Overall workflow

```mermaid
flowchart TD
    A[Raw CSV<br/>18,011 rows] --> B[Remove duplicate participants<br/>17,549 rows]
    B --> C[Select 4 features<br/>known at study entry]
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
    A[Age, sex, BMI,<br/>NAFLD status] --> B[XGBoost] --> C[Probability of death] --> D{0.21 or higher?}
    D -->|Yes| E[Predict: died]
    D -->|No| F[Predict: alive]
```

## Key findings

### SMOTE did not improve the models

With default settings, SMOTE raised recall at the 0.5 threshold but did not improve ROC-AUC for any model. Choosing a better threshold achieves a similar effect without synthetic data, and tuning selected no SMOTE for all four models.

![Effect of SMOTE on each model](images/smote_comparison.png)

### Tuning closed the gap between models

| Model | Default CV ROC-AUC | Tuned CV ROC-AUC | Best settings |
|---|---|---|---|
| KNN | 0.712 | 0.822 | `n_neighbors=201` |
| Logistic Regression | 0.824 | 0.824 | `C=10` |
| Random Forest | 0.739 | 0.824 | `max_features=2`, `min_samples_leaf=100` |
| XGBoost | 0.773 | 0.828 | `learning_rate=0.1`, `max_depth=2`, `n_estimators=100` |

![ROC-AUC before and after tuning](images/tuning_comparison.png)

<details>
<summary>Full comparison of the default models</summary>

![Default model comparison charts](images/model_comparison.png)

</details>

## Dataset

`liver_disease_dataset.csv` contains the `nafld1` data from the R [`survival`](https://github.com/therneau/survival) package, with 462 duplicate rows that the notebook removes. It covers adults with NAFLD and matched controls.

| Column | Meaning | Used as |
|---|---|---|
| `age` | Age at study entry | Feature |
| `male` | 0 = female, 1 = male | Feature |
| `bmi` | Body mass index (28% missing) | Feature |
| `id`, `case.id` | Participant ID, and ID of the matched NAFLD patient | Only to derive `nafld_case` (1 when they are equal) |
| `status` | **0 = alive at last follow-up, 1 = died** | Target |
| `futime` | Days to death or last follow-up | Excluded: only known after the outcome |
| `weight`, `height` | Weight in kg, height in cm | Excluded: summarised by `bmi` |

Only 7.8% of participants died, a ratio of about 12 to 1. The test set keeps these real proportions.

![Training class counts before and after SMOTE](images/class_balance.png)

![Age and BMI distributions by outcome](images/feature_histograms.png)

## Run it

Developed with Python 3.12.

```bash
git clone https://github.com/Pranay0702/liver_disease_prediction-.git
cd liver_disease_prediction-
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook liverDiseasePrediction.ipynb
```

Then choose **Run > Run All Cells**. The charts in `images/` are regenerated on each run. On macOS, XGBoost may also need `brew install libomp`.

## Project structure

```text
├── liverDiseasePrediction.ipynb   # Full analysis
├── liver_disease_dataset.csv      # Data
├── images/                        # Charts used in this README
├── requirements.txt               # Python dependencies
└── README.md
```

## Limitations

- Participants were followed for different lengths of time, so "alive" can simply mean "not followed for long". Survival analysis would handle this properly.
- The model uses only four features, with no blood tests or medical history.
- Predicted probabilities have not been checked for calibration.
- The test set was viewed more than once during development, so small differences between models should be treated as noise.

## Future work

- Add the laboratory results (`nafld2`) and health events (`nafld3`) from the same study, using only records from before each person's study entry.
- Use survival analysis, such as a Cox model or random survival forest.
- Add SHAP explanations, confidence intervals and a calibration curve.

## Reference

Allen AM, Therneau TM, Larson JJ, Coward A, Somers VK, Kamath PS. *Nonalcoholic Fatty Liver Disease Incidence and Impact on Metabolic Burden and Death: A 20 Year Community Study.* Hepatology. 2018;67:1726–1736.
