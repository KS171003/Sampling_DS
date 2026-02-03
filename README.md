# Sampling Techniques on Imbalanced Credit Card Dataset

## Objective

The objective of this assignment is to understand the importance of sampling techniques in handling imbalanced datasets and to analyze how different sampling strategies affect the performance of multiple machine learning models.

Imbalanced datasets are common in real-world applications such as fraud detection, where the minority class is often underrepresented. Without proper sampling, machine learning models tend to be biased toward the majority class.

---

## Dataset

The credit card fraud dataset used in this assignment is highly imbalanced and consists of two classes:

- Class 0: Legitimate transactions
- Class 1: Fraudulent transactions

Dataset source:  
https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv

---

## Methodology

### Step 1: Data Loading

The dataset is loaded using the pandas library and divided into input features and target labels.

### Step 2: Dataset Balancing

To handle class imbalance, the dataset is balanced using the SMOTE (Synthetic Minority Oversampling Technique) method.

### Step 3: Sample Creation

Five different samples are created from the balanced dataset using different random states to ensure variability in training and testing splits.

### Step 4: Sampling Techniques

The following sampling techniques are applied:

- Sampling1: Random Over Sampling
- Sampling2: Random Under Sampling
- Sampling3: SMOTE
- Sampling4: SMOTE with Tomek Links
- Sampling5: No Sampling

### Step 5: Machine Learning Models

Five machine learning models are used:

- M1: Logistic Regression
- M2: Decision Tree Classifier
- M3: Random Forest Classifier
- M4: Support Vector Machine
- M5: Naive Bayes Classifier

Each sampling technique is applied to each model.

---

## Evaluation Metric

Model performance is evaluated using Accuracy Score.

---

## Results

| Model | Sampling1 | Sampling2 | Sampling3 | Sampling4 | Sampling5 |
| ----- | --------- | --------- | --------- | --------- | --------- |
| M1    | 92.16     | 92.16     | 92.16     | 92.16     | 92.16     |
| M2    | 98.37     | 98.37     | 98.69     | 98.69     | 98.37     |
| M3    | 99.02     | 99.02     | 99.02     | 99.02     | 99.02     |
| M4    | 98.04     | 98.04     | 98.04     | 98.04     | 98.04     |
| M5    | 87.25     | 86.93     | 86.27     | 86.27     | 86.6      |

---

## Best Sampling Technique per Model

- M1 (Logistic Regression): Sampling5
- M2 (Decision Tree): Sampling3
- M3 (Random Forest): Sampling1
- M4 (Support Vector Machine): Sampling1
- M5 (Naive Bayes): Sampling1

---

## Discussion

The results demonstrate that sampling techniques significantly influence model performance. Oversampling techniques such as Random Over Sampling and SMOTE generally improve performance for tree-based and ensemble models. Under-sampling may lead to information loss and reduced accuracy.

No single sampling technique is optimal for all models, highlighting the importance of selecting sampling strategies based on model behavior and dataset characteristics.

---

## Conclusion

This assignment highlights the critical role of sampling techniques in handling imbalanced datasets. Appropriate sampling improves model performance and ensures fair evaluation across different machine learning algorithms.

## Author

Kunal Sharma
