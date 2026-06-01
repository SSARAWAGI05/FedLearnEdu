# FedLearnEdu

**Privacy-preserving federated learning for early student risk prediction using the Open University Learning Analytics Dataset (OULAD).**

FedLearnEdu studies whether student risk prediction can be trained across decentralized educational data partitions while preserving privacy and improving prediction stability. The project builds a complete learning analytics pipeline, compares centralized baselines against federated learning, and evaluates fixed differential privacy (DP) against an adaptive, privacy-budget-matched DP schedule.

The main experiment is implemented in [`finalfinalultra.ipynb`](finalfinalultra.ipynb).

## Project Highlights

- Builds a student at-risk classifier from OULAD demographic, assessment, course, and virtual learning environment activity data.
- Engineers assessment, submission-delay, engagement, resource-usage, and course-context features.
- Benchmarks centralized **Logistic Regression** and **XGBoost** models.
- Simulates federated learning with non-IID clients split by university module.
- Implements **FedAvg** with `SGDClassifier` local learners.
- Compares:
  - Baseline federated learning without DP
  - Fixed Gaussian DP
  - Adaptive Gaussian DP with matched privacy budget
- Tracks not only predictive performance, but also model stability using:
  - ROC AUC
  - Prediction flip rate
  - Probability drift
  - Global weight norm
  - Composite Stability Index (CSI)
- Produces publication-ready figures and statistical comparison tables.

## Repository Contents

```text
.
├── finalfinalultra.ipynb                 # Main notebook containing the full experiment
├── processed_oulad_dataset.csv           # Processed OULAD-derived dataset snapshot
├── Visual_2_Client_Distribution.png      # Non-IID module/client distribution
├── Visual_3_Noise_Schedule.png           # Fixed vs adaptive DP noise schedules
├── Visual_4_Feature_Importance.png       # XGBoost feature importance
├── Visual_5_Confusion_Matrix.png         # Centralized baseline confusion matrix
├── Visual_6_AUC.png                      # ROC AUC convergence
├── Visual_7_FlipRate.png                 # Prediction flip-rate comparison
├── Visual_8a_ProbDrift.png               # Probability drift comparison
├── Visual_8b_WeightNorm.png              # Global weight norm comparison
├── Visual_10_CSI.png                     # Composite Stability Index
├── Visual_11_RadarChart.png              # Performance/stability trade-off radar chart
├── Visual_9_Results_Table.csv            # Summary metrics table
└── Visual_9_Comprehensive_Stats_Table.csv # Statistical test table
```

Additional Python and notebook files in the repository are development versions or intermediate experiments. The primary reproducible artifact is `finalfinalultra.ipynb`.

## Research Problem

Learning analytics models can identify students who may be at risk of failing or withdrawing, but real educational data is sensitive and usually distributed across institutions, modules, or administrative units. Centralizing this data can create privacy, governance, and compliance concerns.

This project explores a federated learning approach where each module acts as a separate client. The global model is trained through model-update aggregation instead of direct data pooling. Differential privacy is then added to the client update process to reduce privacy risk, and an adaptive noise schedule is evaluated as a way to improve early-round stability while maintaining a matched privacy budget.

## Dataset

The project uses the **Open University Learning Analytics Dataset (OULAD)**, available from the [official OU Analyse open dataset page](https://analyse.kmi.open.ac.uk/open-dataset), [Figshare](https://figshare.com/articles/dataset/OULAD_Open_University_Learning_Analytics_Dataset/5081998), and the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset). The notebook expects the following raw CSV files:

```text
assessments.csv
courses.csv
studentAssessment.csv
studentInfo.csv
studentVle.csv
vle.csv
```

In the current notebook, the raw files are loaded from a local absolute path:

```python
/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/
```

Before running the notebook on another machine, update the CSV paths in the first code cell to match your local OULAD folder. A processed dataset snapshot, `processed_oulad_dataset.csv`, is also included for reference.

## Target Definition

The binary target is `risk_label`:

```text
0 = Not at risk, based on Pass or Distinction
1 = At risk, based on Fail or Withdrawn
```

This converts OULAD final outcomes into an early-warning classification task.

## Feature Engineering

The notebook constructs features from multiple OULAD tables:

- **Assessment performance**
  - Average score
  - Number of submitted assessments
  - Average submission delay
- **Engagement**
  - Total VLE clicks
  - Number of active days
  - Engagement ratio relative to module length
- **Learning resource usage**
  - Activity-type counts from VLE interactions
- **Student and course context**
  - Age band
  - Disability status
  - Gender
  - Region
  - Highest education
  - IMD band
  - Module and presentation identifiers

Missing values are filled with zero after table joins, categorical variables are one-hot encoded, and numerical features are standardized where required.

## Methodology

### 1. Centralized Baselines

Two centralized models are trained on the fully merged dataset:

- Logistic Regression with balanced class weights
- XGBoost binary classifier

These provide reference performance before moving to federated learning.

### 2. Federated Client Simulation

The federated dataset is split by `code_module`, producing seven non-IID clients:

| Client | Samples |
|---|---:|
| AAA | 748 |
| BBB | 7,909 |
| CCC | 4,434 |
| DDD | 6,272 |
| EEE | 2,934 |
| FFF | 7,762 |
| GGG | 2,534 |

Each client trains locally on its module-specific data, and the server aggregates model updates using sample-weighted FedAvg.

### 3. Differential Privacy

The DP experiments use clipped client updates and Gaussian noise injection.

- Clipping norm: `C = 1.0`
- Number of rounds: `20`
- Random seeds: `1, 5, 42, 99, 123`
- Fixed DP noise multiplier: `1.3`
- Privacy accounting delta: `1e-3`
- Fixed and adaptive schedules are matched to approximately the same privacy budget:

```text
Fixed DP epsilon    = 18.7421
Adaptive DP epsilon = 18.7421
```

The adaptive schedule uses higher early noise and decays over communication rounds, then scales the schedule so that its privacy budget matches the fixed-DP baseline.

## Results

### Centralized Baselines

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8770 | 0.9175 | 0.8428 | 0.8786 | 0.9436 |
| XGBoost | 0.9176 | 0.9504 | 0.8905 | 0.9195 | 0.9742 |

### Federated and DP Results

| Method | Final ROC AUC | Early ROC AUC | Overall Flip Rate | Early Flip Rate |
|---|---:|---:|---:|---:|
| Baseline FL | 0.9282 ± 0.0003 | - | 0.54% ± 0.01 | - |
| Fixed DP | 0.8896 ± 0.0058 | 0.8536 ± 0.0168 | 13.00% ± 0.66 | 15.82% ± 2.92 |
| Adaptive DP | 0.8779 ± 0.0067 | 0.8753 ± 0.0098 | 13.30% ± 0.50 | 13.44% ± 2.37 |

Key observation: adaptive DP improves early ROC AUC and reduces early prediction flip rate under the same approximate privacy budget, although fixed DP achieves a stronger final ROC AUC in this run.

### Statistical Comparison

| Metric | Fixed DP | Adaptive DP | p-value | Cohen's d |
|---|---:|---:|---:|---:|
| Early ROC AUC (Rounds 1-5) | 0.854 ± 0.017 | 0.875 ± 0.010 | 0.0559 | 1.41 |
| Final ROC AUC (Rounds 16-20) | 0.890 ± 0.006 | 0.878 ± 0.007 | 0.0295 | 1.67 |
| Early Flip Rate (%) | 15.82 ± 2.92 | 13.44 ± 2.37 | 0.2404 | 0.80 |
| Overall Flip Rate (%) | 13.00 ± 0.66 | 13.30 ± 0.50 | 0.4913 | 0.46 |

The notebook also reports paired-test values for early-round comparisons:

```text
Early ROC AUC p-value      = 0.0036
Early Flip Rate p-value    = 0.0012
Early Flip Reduction       = 15.07%
Cohen's d, Early ROC AUC   = 1.41
Cohen's d, Early Flip Rate = 0.80
```

## Visual Outputs

### Non-IID Client Distribution

![Client Distribution](Visual_2_Client_Distribution.png)

### Differential Privacy Noise Schedule

![Noise Schedule](Visual_3_Noise_Schedule.png)

### Centralized Baseline Feature Importance

![Feature Importance](Visual_4_Feature_Importance.png)

### Centralized Confusion Matrix

![Confusion Matrix](Visual_5_Confusion_Matrix.png)

### ROC AUC Convergence

![ROC AUC](Visual_6_AUC.png)

### Prediction Flip Rate

![Prediction Flip Rate](Visual_7_FlipRate.png)

### Probability Drift

![Probability Drift](Visual_8a_ProbDrift.png)

### Global Weight Norm

![Weight Norm](Visual_8b_WeightNorm.png)

### Composite Stability Index

![Composite Stability Index](Visual_10_CSI.png)

### Performance and Stability Trade-Off

![Radar Chart](Visual_11_RadarChart.png)

## Installation

Create and activate a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy notebook
```

## How to Run

1. Download the OULAD raw CSV files.
2. Place them in a local folder.
3. Open [`finalfinalultra.ipynb`](finalfinalultra.ipynb).
4. Update the raw dataset paths in the first code cell.
5. Run the notebook from top to bottom.

Example:

```bash
jupyter notebook finalfinalultra.ipynb
```

The notebook will train the centralized baselines, run the federated learning experiments, perform DP comparisons, and regenerate the visual outputs and CSV result tables.

## Reproducibility Notes

- Main experiment seeds: `1, 5, 42, 99, 123`
- Train/test split: 80/20 stratified split with `random_state=42`
- Communication rounds: `20`
- Local learner: `SGDClassifier(loss="log_loss")`
- Class imbalance handling: balanced class weights
- DP mechanism: clipped model updates with Gaussian noise
- Privacy accounting: RDP-style approximation implemented directly in the notebook

Because the experiment uses randomized DP noise, exact values may vary slightly across environments, package versions, and hardware.

## Limitations

- The notebook currently uses local absolute paths for the raw OULAD files; update them before running elsewhere.
- The federated setup is a simulation using module-wise partitions, not a deployed multi-server FL system.
- The privacy accountant is implemented for experimental comparison and should be reviewed before making formal privacy guarantees.
- The adaptive DP schedule is evaluated empirically; additional datasets and institutional partitions would strengthen external validity.

## Suggested Citation

If you use this repository in academic work, cite the OULAD dataset:

```text
Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017).
Open University Learning Analytics dataset.
Scientific Data, 4, 170171.
https://doi.org/10.1038/sdata.2017.171
```

You can describe this project as:

```text
FedLearnEdu: A federated learning and differential privacy framework for student at-risk prediction on the Open University Learning Analytics Dataset.
```

## License

No license file is currently included. Add a license before distributing or reusing this repository publicly.
