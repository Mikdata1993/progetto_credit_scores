# Credit Risk PD Scorecard

### End-to-End Probability of Default Modelling with Weight of Evidence, Logistic Regression and Credit Scorecard Development

## Overview

This project develops an end-to-end **Probability of Default (PD) Credit Scorecard**
using a public consumer lending dataset.

The objective is to reproduce the main analytical steps involved in the
development and validation of an interpretable credit risk model, starting
from raw borrower and loan information and ending with:

- individual Probability of Default estimates;
- an interpretable Credit Score;
- an additive Master Scorecard;
- borrower-level score explainability;
- illustrative Risk Grades.

The modelling framework is based on a traditional and interpretable
credit scorecard methodology combining:

- Data Quality Assessment;
- Exploratory Data Analysis;
- Optimal Binning;
- Weight of Evidence (WoE);
- Information Value (IV);
- Logistic Regression;
- multicollinearity and coefficient diagnostics;
- Fold-wise Cross-Validation;
- out-of-sample validation;
- discrimination and calibration analysis;
- Threshold Analysis;
- Population Stability Index (PSI);
- PD-to-Score transformation;
- Risk Grade segmentation.

## Key Results

The final model achieves the following performance on the hold-out Test Set:

| Metric | Test Set |
|---|---:|
| ROC-AUC | 0.8257 |
| Gini | 0.6513 |
| KS Statistic | 0.4894 |
| Brier Score | 0.1158 |
| Baseline Brier Score | 0.1708 |
| Calibration Intercept | -0.0628 |
| Calibration Slope | 0.9624 |

The project is intended as a **methodological and portfolio demonstration
of Credit Risk Modelling** and should not be interpreted as a regulatory,
IRB, IFRS 9 or production-ready credit decision model.

## Business Objective

The objective of the project is to estimate the **Probability of Default (PD)**
of individual borrowers using information available on the customer and the
requested loan.

For each borrower, the model estimates:

**PD = P(Default | Borrower and Loan Characteristics)**

The project does not focus exclusively on classification accuracy. In credit
risk modelling, particular attention is given to:

- **Discrimination:** the ability to rank borrowers from lower to higher risk;
- **Calibration:** the consistency between predicted PDs and observed default rates;
- **Interpretability:** the ability to understand the contribution of individual
  risk characteristics;
- **Stability:** the consistency of model inputs and outputs across development
  and hold-out samples;
- **Transparency:** the transformation of the statistical model into an additive
  and interpretable Credit Scorecard.

The final Logistic Regression produces individual PD estimates that are
subsequently transformed into a Credit Score where:

**Higher Score → Lower PD → Lower Estimated Credit Risk**

**Lower Score → Higher PD → Higher Estimated Credit Risk**


## Dataset

The project uses the public **Credit Risk Dataset** available on Kaggle,
containing borrower, loan and credit-history information.

**Source:** Kaggle — Credit Risk Dataset

The dataset is used exclusively for educational and portfolio purposes.

The target variable is:

`loan_status`

where:

- `0` = Non-Default
- `1` = Default

After data quality checks and duplicate treatment, the modelling dataset
contains approximately **32,400 observations**.

The observed default rate is approximately **21.9%**, resulting in a
moderately imbalanced binary classification problem.


### Target Distribution

The target distribution shows that approximately 21.9% of observations
belong to the Default class, while approximately 78.1% are classified as
Non-Default.

![Target Distribution](figures/default.png)

The available information includes variables related to:

- borrower age and income;
- home ownership;
- employment length;
- loan purpose;
- loan amount;
- loan amount relative to income;
- previous default information;
- credit history length.

### Leakage and Circularity Considerations

Two available variables are deliberately excluded from model training:

- `loan_grade`
- `loan_int_rate`

`loan_grade` may reflect the output of a previous credit risk assessment
process rather than purely raw borrower information.

`loan_int_rate` may incorporate risk-based pricing information and is strongly
related to the credit assessment represented by `loan_grade`.

Their inclusion could therefore introduce circularity and artificially
increase the apparent predictive performance of the PD model.

For this reason, both variables are retained only for diagnostic purposes
and are excluded from the model features.

## Methodology

The project follows a structured credit risk modelling workflow designed to
preserve interpretability and separate model development from final
out-of-sample assessment.

The main modelling pipeline is:

**Raw Data**  
↓  
**Data Quality Assessment & Cleaning**  
↓  
**Exploratory Data Analysis**  
↓  
**Stratified Train / Test Split**  
↓  
**Missing Value Treatment**  
↓  
**Optimal Binning**  
↓  
**Weight of Evidence (WoE) Transformation**  
↓  
**Information Value (IV) Analysis**  
↓  
**Feature Selection**  
↓  
**Multicollinearity Diagnostics (VIF)**  
↓  
**Logistic Regression**  
↓  
**Fold-wise Cross-Validation**  
↓  
**Out-of-Sample Test Validation**  
↓  
**Discrimination & Calibration Analysis**  
↓  
**Threshold Analysis & Risk Deciles**  
↓  
**Population Stability Analysis**  
↓  
**PD-to-Credit-Score Transformation**  
↓  
**Master Scorecard & Borrower Explainability**  
↓  
**Illustrative Risk Grades**


### Train / Test Design

A stratified **70/30 Train-Test split** is used to preserve the observed
default rate across the two samples.

The Development Sample is used for model development, while the hold-out
Test Set is reserved for final out-of-sample assessment after the split.

The final Optimal Binning rules and WoE transformations are estimated on the
Development Sample and subsequently applied to the Test Set without refitting.


### Optimal Binning and Weight of Evidence

Continuous and categorical predictors are transformed using **Optimal
Binning** and **Weight of Evidence (WoE)**.

For a given bin, WoE measures the relative concentration of non-default and
default observations:

**WoE = ln(% Non-Defaults / % Defaults)**

Under the convention adopted in this project:

- positive WoE values identify relatively more favourable risk profiles;
- negative WoE values identify relatively riskier profiles.

WoE transformation provides several advantages for traditional credit
scorecard development:

- improved interpretability;
- treatment of non-linear relationships;
- natural handling of risk segmentation;
- compatibility with Logistic Regression;
- direct transformation into scorecard points.


### Information Value and Feature Selection

Information Value (IV) is used as a diagnostic measure of the univariate
predictive strength of each WoE-transformed characteristic.

The final model contains seven predictors:

1. `loan_percent_income`
2. `person_income`
3. `person_home_ownership`
4. `cb_person_default_on_file`
5. `loan_intent`
6. `loan_amnt`
7. `person_emp_length`

Variables with very limited Information Value are excluded from the final
model.

Multicollinearity is subsequently assessed using the **Variance Inflation
Factor (VIF)**. All final WoE-transformed predictors show VIF values below 2,
providing no evidence of material linear multicollinearity.


### Logistic Regression

The final PD model is estimated using Logistic Regression on the selected
WoE-transformed predictors.

The model takes the form:

**logit(PD) = β₀ + β₁WoE₁ + β₂WoE₂ + ... + βₖWoEₖ**

All coefficients in the final specification are negative under the WoE
convention adopted in the project.

Therefore, more favourable WoE values are associated with lower estimated
log-odds of default.

Coefficient magnitude alone is not interpreted as a global measure of
feature importance, since the effective contribution of a characteristic
also depends on the range of WoE values observed across its bins.

## Validation Strategy

Model validation is performed using both **Stratified K-Fold Cross-Validation**
on the Development Sample and a separate **hold-out Test Set**.

### Fold-wise Cross-Validation

A 5-fold Stratified Cross-Validation procedure is used to assess the stability
of model discrimination.

Within each fold, Optimal Binning and WoE transformations are re-estimated
using only the corresponding training fold and are subsequently applied to
the validation fold.

This approach reduces the optimistic bias that would arise from evaluating
validation observations using WoE transformations estimated on the entire
Development Sample.

The procedure is not presented as a fully nested validation of the complete
modelling pipeline, since preliminary imputation parameters and IV-based
feature selection are defined at Development Sample level.

The separate hold-out Test Set therefore remains the main out-of-sample
assessment of the final model.


## Model Performance

The final model shows strong consistency between cross-validation and
hold-out performance:

| Metric | OOF / CV | Test Set |
|---|---:|---:|
| ROC-AUC | 0.8279 | 0.8257 |
| Gini | 0.6559 | 0.6513 |
| KS Statistic | 0.5000 | 0.4894 |

The limited deterioration between Development and Test performance provides
favourable evidence regarding the model's ability to generalize to unseen
observations from the available dataset.

### Discrimination

On the hold-out Test Set, the model achieves:

- **ROC-AUC:** 0.8257
- **Gini:** 0.6513
- **KS Statistic:** 0.4894

These results indicate good ranking ability: borrowers assigned higher PDs
tend to exhibit materially higher observed default risk.


### Calibration

Probability calibration is evaluated separately from discrimination.

The main Test Set calibration metrics are:

| Metric | Value |
|---|---:|
| Brier Score | 0.1158 |
| Baseline Brier Score | 0.1708 |
| Calibration Intercept | -0.0628 |
| Calibration Slope | 0.9624 |

The model Brier Score is materially lower than the constant-probability
baseline, indicating that the estimated PDs contain meaningful predictive
information.

The Calibration Intercept is close to 0 and the Calibration Slope is close
to 1, suggesting reasonable global calibration.

More granular analyses nevertheless identify local and non-linear deviations
between predicted PDs and observed default frequencies. The model is therefore
not described as perfectly calibrated.

No post-hoc recalibration is performed on the Test Set, since doing so would
compromise its role as an independent hold-out sample.

![Calibration Curve](figures/calibration_curve.png)

### Risk Ranking by OOF Deciles

Out-of-Fold PDs are also divided into ten equally populated risk groups.

Observed Default Rates increase monotonically across the ten deciles:

| Risk Decile | Observed Default Rate |
|---:|---:|
| 1 | 2.07% |
| 2 | 5.29% |
| 3 | 7.23% |
| 4 | 10.14% |
| 5 | 11.90% |
| 6 | 14.81% |
| 7 | 17.81% |
| 8 | 23.62% |
| 9 | 40.61% |
| 10 | 85.24% |

This strictly increasing pattern provides additional evidence that the model
successfully ranks borrowers from relatively lower to higher observed risk.

## Threshold Analysis

Classification thresholds are analysed using **Out-of-Fold probabilities**
from the Development Sample rather than the hold-out Test Set.

This avoids selecting a decision threshold directly on the final evaluation
sample.

The conventional 0.50 threshold is not automatically appropriate for this
credit risk problem. At this threshold, the model achieves high specificity
but identifies only approximately 48% of observed defaults.

Lower thresholds increase Default Recall but simultaneously increase the
number of performing borrowers classified as Default.

Among the thresholds analysed, a threshold of 0.375 produces the highest
F1-score. However, this is not interpreted as an economically optimal lending
cut-off.

A production credit decision threshold would require additional information
not available in the dataset, including:

- Loss Given Default (LGD);
- Exposure at Default (EAD);
- expected margin and profitability;
- costs associated with False Positives and False Negatives;
- pricing;
- operational constraints;
- institutional Risk Appetite.

The Threshold Analysis is therefore interpreted as a statistical study of
the trade-off between Default detection and False Positive classification,
rather than as a final lending policy.


## Credit Scorecard

The PD model is transformed into an interpretable Credit Score using a
standard scorecard scaling framework.

The transformation uses **Good:Bad Odds**, defined as:

**Odds = P(Non-Default) / P(Default)**

The following scaling parameters are adopted:

| Parameter | Value |
|---|---:|
| Base Score | 600 |
| Base Odds | 50:1 |
| Base PD | 1.9608% |
| Points to Double the Odds (PDO) | 20 |
| Factor | 28.8539 |
| Offset | 487.1229 |

The Base Score and Base Odds are scaling conventions and do not represent
the average borrower in the dataset.

The score transformation is:

**Score = Offset + Factor × ln((1 - PD) / PD)**

Therefore:

**Higher Score → Higher Good:Bad Odds → Lower PD**

and:

**Lower Score → Lower Good:Bad Odds → Higher PD**

With the selected scaling:

**Score 600 ↔ Good:Bad Odds 50:1 ↔ PD 1.9608%**

The PDO parameter is set to 20, meaning that every 20-point increase in
Credit Score doubles the Good:Bad Odds.


### Score Distribution

On the hold-out Test Set, the Credit Score distribution is approximately:

| Statistic | Score |
|---|---:|
| Minimum | 377.06 |
| 10th Percentile | 471.85 |
| 25th Percentile | 511.22 |
| Median | 544.19 |
| Mean | 537.80 |
| 75th Percentile | 571.24 |
| 90th Percentile | 591.01 |
| Maximum | 644.03 |

The score is a deterministic monotonic transformation of the underlying PD.

The Pearson correlation between PD and Score is approximately **-0.953**,
while the Spearman rank correlation is **-1.000**.

The perfect negative rank correlation confirms that the PD-to-Score
transformation preserves the model ranking exactly.


### Additive Score Decomposition

The Logistic Regression can be converted into an additive scorecard:

**Total Score = Base Points + Σ Feature Points**

where:

**Feature Points_j = -Factor × β_j × WoE_j**

and:

**Base Points = Offset - Factor × Intercept**

For the final model:

**Base Points ≈ 524.96**

Each borrower score can therefore be decomposed into the individual
contribution of every model characteristic.

The implementation includes a mathematical consistency check between:

1. the score calculated directly from the predicted PD; and
2. the score reconstructed from Base Points and individual Feature Points.

The maximum observed reconstruction difference is effectively zero,
confirming the internal consistency of the scorecard implementation.

## Master Scorecard

The final Master Scorecard maps each characteristic bin to its corresponding
WoE value, Logistic Regression coefficient and score contribution.

The range between the most favourable and least favourable score contribution
provides an intuitive indication of the potential score movement associated
with each characteristic.

| Feature | Point Range |
|---|---:|
| `loan_percent_income` | 77.25 |
| `person_income` | 69.36 |
| `person_home_ownership` | 44.72 |
| `cb_person_default_on_file` | 32.30 |
| `loan_amnt` | 30.72 |
| `loan_intent` | 29.90 |
| `person_emp_length` | 3.56 |

`loan_percent_income` presents the largest point range across its observed
bins, followed by `person_income`.

This should not be interpreted as a global or causal feature-importance
ranking. The point range measures the maximum potential score difference
between the most favourable and least favourable bins of each characteristic,
without considering the frequency with which borrowers fall into those bins.


## Borrower-Level Explainability

A key advantage of the WoE Logistic Regression scorecard is its additive
structure.

For an individual borrower, the final Credit Score can be reconstructed as:

**Total Score = Base Points + Feature Points₁ + ... + Feature Pointsₖ**

For each characteristic, the explanation chain is:

**Raw Value → Bin → WoE → Logistic Coefficient → Score Points**

This makes it possible to identify which borrower characteristics contribute
positively or negatively to the final Credit Score.

The project includes borrower-level explanations showing:

- the original characteristic value;
- the assigned Optimal Binning interval or category;
- the corresponding WoE;
- the Logistic Regression coefficient;
- the resulting score contribution.

These contributions are predictive associations learned from the available
data and should not be interpreted as causal effects.


## Illustrative Risk Grades

The continuous PD estimates are also mapped into six illustrative Risk Grades.

Candidate PD thresholds are evaluated on the Development Sample using
Out-of-Fold predictions. Their population size and monotonicity of observed
Default Rates are assessed before the thresholds are frozen and subsequently
applied to the hold-out Test Set.

The final illustrative segmentation is:

| Grade | Risk Level | PD Range | Approximate Credit Score |
|---|---|---|---|
| A | Very Low Risk | PD < 3% | Score > 587.42 |
| B | Low Risk | 3% ≤ PD < 5% | 572.08 < Score ≤ 587.42 |
| C | Moderate-Low Risk | 5% ≤ PD < 10% | 550.52 < Score ≤ 572.08 |
| D | Moderate Risk | 10% ≤ PD < 20% | 527.12 < Score ≤ 550.52 |
| E | High Risk | 20% ≤ PD < 40% | 498.82 < Score ≤ 527.12 |
| F | Very High Risk | PD ≥ 40% | Score ≤ 498.82 |

These grades are intended exclusively as an interpretable risk segmentation.
They are not regulatory ratings, external agency ratings or lending approval
categories.


### Out-of-Sample Risk Grade Validation

Applying the frozen Risk Grade thresholds to the hold-out Test Set produces
the following observed Default Rates:

| Grade | Population | Mean Predicted PD | Observed Default Rate |
|---|---:|---:|---:|
| A | 12.59% | 2.02% | 2.78% |
| B | 11.84% | 3.97% | 6.26% |
| C | 19.59% | 7.28% | 8.82% |
| D | 20.26% | 14.52% | 15.79% |
| E | 17.12% | 28.73% | 21.80% |
| F | 18.60% | 65.43% | 65.15% |

The observed Default Rate remains strictly monotonic:

**2.78% → 6.26% → 8.82% → 15.79% → 21.80% → 65.15%**

![Observed Default Rate by Risk Grade](figures/risk_grades_default_rate.png)

Therefore:

**A → B → C → D → E → F**

corresponds to a progressive increase in observed credit risk on the
hold-out sample.

The comparison between Development OOF and Test populations also shows
limited changes in the proportion of borrowers assigned to each grade,
providing favourable evidence of sample consistency within the available
Train-Test split.

The grade-level comparison also highlights that ranking and calibration are
distinct properties. In particular, Grade E preserves its correct position
in the risk ordering despite a difference between mean predicted PD and the
observed Default Rate.

## Model Stability

Population stability is assessed by comparing the Development Sample and the
hold-out Test Set using the **Population Stability Index (PSI)**.

The PD distribution shows:

**PD Distribution PSI = 0.0017**

Feature-level PSI values are also very low. The largest observed value is:

**Maximum Feature PSI = 0.001479 (`loan_amnt`)**

Using common indicative PSI thresholds, these values do not suggest material
distribution shifts between the Development and Test samples.

This result should nevertheless be interpreted carefully.

Both samples originate from the same underlying dataset and do not represent
different origination periods or economic cycles. The analysis therefore
primarily measures **sample stability within the available Train-Test split**
rather than true temporal stability.

A production model would require Out-of-Time monitoring across different
observation periods, vintages and economic conditions.


## Limitations and Regulatory Considerations

This project is designed as a methodological demonstration of Credit Risk
Modelling using public data. It is not a production-ready or regulatory
credit risk model.

The main limitations are described below.


### Public Dataset

The model is developed using a public consumer lending dataset rather than
an actual banking portfolio.

Several types of information commonly available in financial institutions
are therefore unavailable, including detailed product characteristics,
behavioural information, complete borrower performance histories and
origination process information.


### Definition of Default

The target variable `loan_status` is used as a proxy for credit default.

The dataset does not provide sufficient information to verify that this
event corresponds to a specific prudential or regulatory definition of
default.

The estimated PD should therefore be interpreted as the probability of the
event represented by `loan_status` in the available dataset.


### Absence of Out-of-Time Validation

The dataset does not provide a sufficiently complete time dimension to
construct a genuine Out-of-Time validation framework.

A hold-out Test Set is used for final out-of-sample assessment, but this
cannot evaluate model behaviour across different economic cycles or
origination periods.


### PD Interpretation

The model estimates statistical probabilities relative to the observed
target event.

No explicit transformation into regulatory **Point-in-Time (PIT)**,
**Through-the-Cycle (TTC)** or other institution-specific PD definitions is
performed.

The resulting PDs should therefore not be interpreted as IRB or IFRS 9
regulatory estimates.


### Risk Grades

The A-F Risk Grades are illustrative segmentation tools constructed from
candidate PD thresholds evaluated on Out-of-Fold Development predictions and
subsequently frozen before application to the Test Set.

They do not represent regulatory rating classes, external agency ratings or
internally approved bank rating grades.


### Credit Decision Threshold

The project analyses classification thresholds but does not define a final
credit approval or rejection cut-off.

Such a decision would require additional economic and institutional
information including LGD, EAD, profitability, pricing, operating costs,
Risk Appetite and the asymmetric economic consequences of different
classification errors.


### Calibration

Global calibration is reasonable, but granular analyses identify local
differences between predicted PDs and observed Default Rates.

A real-world implementation would require continued calibration monitoring
and potentially recalibration on independent future data if persistent and
material deviations emerged.


### Model Governance and Monitoring

The project covers the main statistical stages of scorecard development and
validation but does not implement a complete Model Risk Management framework.

A production implementation would additionally require:

- periodic performance monitoring;
- backtesting on new observations;
- Out-of-Time validation;
- feature and score distribution monitoring;
- model version control;
- formal model documentation;
- independent model validation;
- change management and governance procedures.


### Fairness and Compliance

The project does not constitute a complete assessment of fairness, disparate
impact or compliance with regulations governing automated credit decisions.

A real-world implementation would require dedicated analysis of potential
unintended discriminatory effects and compliance with the applicable legal
and institutional framework.


### Predictive, Not Causal

The model is designed for **prediction and risk ranking**, not causal
inference.

WoE values, Logistic Regression coefficients and score contributions describe
statistical associations observed in the available data.

They should not be interpreted as evidence that changing an individual
borrower characteristic would causally produce the corresponding change in
Probability of Default.

## Repository Structure

The repository is organized as follows:

```text
progetto_credit_scores/
│
├── credit_risk.py
├── README.md
│
├── data/
│   └── credit_risk_dataset.xlsx
│
└── figures/
    └── default.png
    
```

- `credit_risk.py` contains the complete end-to-end modelling workflow,
  including data preparation, exploratory analysis, WoE transformation,
  model estimation, validation, scorecard construction and Risk Grades.

- `data/` contains the dataset used for the analysis.

- `figures/` contains graphical outputs generated during the project.

- `README.md` provides an overview of the methodology, results and main
  limitations of the project.


## Technologies

The project is implemented in **Python**.

Main libraries include:

- `pandas` — data manipulation and analysis;
- `numpy` — numerical operations;
- `matplotlib` — data visualization;
- `seaborn` — statistical visualization;
- `scikit-learn` — Logistic Regression, model validation and performance metrics;
- `optbinning` — Optimal Binning and Weight of Evidence transformation;
- `statsmodels` — statistical diagnostics and coefficient analysis;
- `scipy` — statistical calculations.


## How to Run

1. Clone or download the repository.

2. Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure the dataset is available in the `data/` directory.

4. If necessary, update the dataset path in `credit_risk.py` according to
   the local project directory.

5. Run:

```bash
python credit_risk.py
```

The script reproduces the complete modelling workflow, including:

- data quality analysis;
- exploratory analysis;
- Train-Test preparation;
- Optimal Binning and WoE transformation;
- feature selection;
- Logistic Regression estimation;
- Cross-Validation;
- out-of-sample validation;
- discrimination and calibration analysis;
- Threshold Analysis;
- PSI analysis;
- Credit Score construction;
- Master Scorecard;
- borrower-level explainability;
- Risk Grade validation.


## Conclusion

This project demonstrates the end-to-end development of an interpretable
Probability of Default Credit Scorecard using a traditional credit risk
modelling framework based on **Optimal Binning, Weight of Evidence and
Logistic Regression**.

The final model achieves:

- **ROC-AUC:** 0.8257
- **Gini:** 0.6513
- **KS Statistic:** 0.4894
- **Brier Score:** 0.1158

The hold-out results remain close to those observed during Development
Cross-Validation, providing favourable evidence of out-of-sample
generalization within the available dataset.

Beyond predictive performance, the project emphasizes model transparency.

Individual PD estimates are transformed into an interpretable Credit Score
and subsequently decomposed into the contribution of each borrower
characteristic:

**Raw Characteristic → Bin → WoE → Logistic Model → PD → Credit Score**

The final score can also be reconstructed as:

**Credit Score = Base Points + Σ Feature Points**

allowing the statistical model to be translated into an additive and
auditable scorecard.

Illustrative Risk Grades provide an additional layer of risk segmentation,
with observed Default Rates remaining monotonic from Grade A to Grade F on
the hold-out Test Set.

The project therefore demonstrates practical skills across the main stages
of a credit risk modelling workflow:

**Data Preparation → Risk Analysis → Scorecard Development → Model Validation
→ Credit Scoring → Explainability**

Given the limitations of the public dataset, the resulting model should be
interpreted as a methodological portfolio project rather than a regulatory
or production-ready credit decision system.