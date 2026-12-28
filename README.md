
# Group 12 – Precision Agriculture Data Analysis

## Project Overview

This project focuses on the analysis of a Precision Agriculture Monitoring Dataset and the application of Machine Learning techniques to classify environmental conditions.

The main objective is to explore, clean, analyze and prepare agricultural sensor data, then establish baseline Machine Learning models to evaluate their predictive performance.

The project follows a structured workflow covering data preparation, exploratory data analysis, temporal and spatial analysis, validation strategies, preprocessing and baseline model evaluation.

## Dataset Description

The project uses a Precision Agriculture Monitoring Dataset containing:

- **Number of observations:** 15,000
- **Original features:** 32
- **Target variable:** `environmental_condition`
- **Number of classes:** 5

### Target Classes

The target variable contains five environmental condition classes:

1. Optimal
2. Dry_Stress
3. Heat_Stress
4. High_Humidity
5. Adverse

## Project Workflow

The project is organized into four main phases.

### Phase 01 – Initial Data Preparation

This phase focuses on understanding and preparing the original dataset.

Main tasks:
- Dataset loading and inspection.
- Data types and structure analysis.
- Missing values and duplicate detection.
- Data quality assessment.
- Target leakage identification and prevention.
- Exploratory data analysis.
- Creation of cleaned datasets and metadata.

### Phase 02 – Exploratory and Temporal Analysis

This phase investigates the statistical, temporal and spatial characteristics of the dataset.

Main tasks:
- Descriptive statistical analysis.
- Data distribution and outlier analysis.
- Correlation analysis.
- Temporal patterns and seasonality.
- Stationarity analysis.
- Autocorrelation and partial autocorrelation.
- Spatial and sensor-related diagnostics.

### Phase 03 – Validation Strategy and Data Splitting

This phase establishes reliable validation strategies to evaluate Machine Learning models.

Main tasks:
- Stratified data splitting.
- Temporal data splitting.
- Spatial validation analysis.
- Class distribution analysis.
- Prevention of data leakage between training and validation sets.
- Definition of validation configurations.

### Phase 04 – Preprocessing, Feature Engineering and Baseline Models

This phase implements leakage-safe preprocessing and evaluates baseline Machine Learning models.

Main tasks:
- Missing value imputation.
- Categorical feature encoding.
- Numerical feature scaling.
- Temporal feature engineering.
- Implementation of baseline classifiers.
- Cross-validation and performance evaluation.
- Comparison of baseline results.

### Baseline Models

Three baseline strategies are evaluated using Scikit-learn's `DummyClassifier`:

| Model | Description |
|---|---|
| Most Frequent | Always predicts the majority class. |
| Stratified | Predicts randomly according to training class proportions. |
| Uniform | Predicts all classes with equal probability. |

### Evaluation Metrics

The models are evaluated using:

- Accuracy
- Macro-F1 Score
- Weighted F1 Score
- Balanced Accuracy
- Precision and Recall
- Confusion Matrix
- Training and Inference Time

Four validation strategies are considered:

- Stratified Cross-Validation.
- Temporal Cross-Validation.
- Group-based validation by sensor.
- Group-based validation by field zone.

## Repository Structure

The repository is organized as follows:

```text
Group12_Data_Analysis/
│
├── README.md
├── requirements.txt
│
├── Report/
│   └── Group12_Report.pdf
│
├── Presentation/
│   └── Group12_Presentation.pptx
│
├── Source_Code/
│   ├── Phase01.ipynb
│   ├── Phase02.ipynb
│   ├── Phase03.ipynb
│   ├── Phase04_baselines.ipynb
│   ├── evaluate.py
│   └── temporal_features.py
│
├── Data/
│   ├── precision_agriculture_dataset.csv
│   ├── data_clean.csv
│   └── ...
│
└── Results/
    ├── Figures/
    └── Tables/
```

## Technologies and Tools

The project uses the following technologies:

- **Programming Language:** Python
- **Development Environment:** Jupyter Notebook
- **Data Manipulation:** Pandas and NumPy
- **Data Visualization:** Matplotlib and Seaborn
- **Statistical Analysis:** SciPy and Statsmodels
- **Machine Learning:** Scikit-learn
- **Imbalanced Learning:** Imbalanced-learn
- **Version Control:** Git and GitHub

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/celina331/Group12_Data_Analysis.git
```

### 2. Navigate to the project directory

```bash
cd Group12_Data_Analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

On Windows:

```bash
venv\Scripts\activate
```

### 5. Install the dependencies

```bash
pip install -r requirements.txt
```

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

## Important Methodological Considerations

- The original dataset is preserved unchanged.
- Target leakage is explicitly considered during data preparation.
- Preprocessing operations are fitted only on training data within each validation fold.
- Temporal features use past observations only.
- The target variable is never used to generate lag features.
- The test dataset remains untouched until final evaluation.

## Project Status

The project includes the four main phases of data analysis and baseline evaluation.

Further Machine Learning models can be developed and compared against the established baseline results.

## Team

**Group 12**

Precision Agriculture Data Analysis and Machine Learning Project.

## Academic Year

2026–2027
