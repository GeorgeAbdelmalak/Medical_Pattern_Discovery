# Medical Pattern Discovery
### Discovering Symptom-Disease Relationships Using Apriori

## Overview

This project applies the Apriori algorithm to a medical dataset to identify frequent symptom combinations and discover association rules between symptoms and diseases.

The main goal is to explore patterns in medical records using Data Mining techniques and understand how different symptoms frequently occur together and relate to specific disease labels.

The project also includes a Streamlit dashboard that allows users to explore the dataset, adjust mining parameters, and examine the generated association rules.

**Note:** This project is intended for educational purposes and is not a medical diagnostic tool.

## Dataset

The project uses a structured medical dataset containing symptom indicators and their corresponding disease labels.

| Attribute | Value |
|---|---:|
| Total Records | 4,920 |
| Number of Symptoms | 132 |
| Number of Diseases | 41 |
| Target Column | `prognosis` |

Each record represents a case with binary symptom values and an associated disease label.

## Methodology

The project follows several steps:

### 1. Data Preprocessing

- Loading and inspecting the dataset.
- Cleaning column names and disease labels.
- Selecting symptom features.
- Preparing the data in a transaction format suitable for Apriori.

### 2. Frequent Itemset Mining

The Apriori algorithm is used to identify frequently occurring symptom combinations based on a minimum support threshold.

### 3. Association Rule Generation

Association rules are generated from the frequent itemsets and evaluated using Support, Confidence, and Lift.

### 4. Symptom-Disease Analysis

The discovered symptom patterns are analyzed against disease labels to identify their associations with different diseases.

The analysis also includes disease-specific metrics and redundancy pruning to keep the resulting patterns more useful and interpretable.

### 5. Results and Visualization

The generated results are analyzed using statistical metrics and visualizations to understand the frequency and strength of the discovered associations.

## Evaluation Metrics

The project uses three main metrics:

**Support**

Measures how frequently a particular itemset appears in the dataset.

**Confidence**

Measures how often the consequent appears in records containing the antecedent.

**Lift**

Measures the strength of an association compared with what would be expected if the items were independent.

- Lift = 1: No association beyond independence.
- Lift > 1: Positive association.
- Lift < 1: Negative association.

## Visualizations

The project includes several visualizations to help explore the results.

### Support, Confidence, and Lift

![Support Confidence Lift](support_confidence_lift.png)

### Disease Metrics Heatmap

![Disease Metrics Heatmap](disease_metrics_heatmap.png)

### Symptom Co-occurrence

![Symptom Co-occurrence](symptom_cooccurrence.png)

### Symptom-Disease Distribution

![Symptom Disease Distribution](symptom_disease_distribution.png)

### Transaction Length Distribution

![Transaction Lengths](transaction_lengths.png)

## Streamlit Dashboard

The project includes an interactive dashboard built with Streamlit.

It provides the following sections:

- **Dataset Overview:** Explore dataset statistics, symptom frequencies, and disease distributions.
- **Apriori Results:** Run the Apriori algorithm using adjustable parameters.
- **Rules Explorer:** Browse and filter the generated association rules.
- **Disease Analysis:** Explore symptom associations for individual diseases.
- **Visualizations:** View different plots generated during the analysis.

Users can adjust parameters such as minimum support, minimum confidence, and minimum lift to explore different sets of association rules.

## Technologies Used

- Python
- Pandas
- NumPy
- MLxtend
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook

## Project Structure

```text
Medical-Pattern-Discovery/
│
├── app.py
├── run_analysis.py
├── medical_apriori.ipynb
├── Training.csv
├── apriori_rules.csv
├── all_rules.csv
├── disease_metrics_heatmap.png
├── support_confidence_lift.png
├── symptom_cooccurrence.png
├── symptom_disease_distribution.png
├── transaction_lengths.png
├── Medical_Pattern_Discovery_Report.pdf
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/GeorgeAbdelmalak/Medical-Pattern-Discovery.git
cd Medical-Pattern-Discovery
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebook

```bash
jupyter notebook medical_apriori.ipynb
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

## What I Learned

Working on this project provided practical experience with:

- Implementing the Apriori algorithm.
- Frequent itemset and association rule mining.
- Evaluating rules using Support, Confidence, and Lift.
- Preparing and analyzing structured datasets.
- Visualizing data mining results.
- Building interactive applications with Streamlit.

## Disclaimer

This project is for educational and data mining purposes only. The discovered associations represent patterns in the dataset and are not clinically validated. They should not be used for medical diagnosis or treatment decisions.

## Author

**George Abdelmalak**

[GitHub Profile](https://github.com/GeorgeAbdelmalak)
