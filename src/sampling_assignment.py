import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek


# 1. Load Dataset
df = pd.read_csv("../data/Creditcard_data.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

print("Original class distribution:")
print(y.value_counts())

# 2. Balance dataset using SMOTE
smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X, y)

# 3. Create 5 samples
samples = [
    train_test_split(X_balanced, y_balanced, test_size=0.2, random_state=i)
    for i in range(1, 6)
]

# 4. Sampling techniques
sampling_methods = {
    "Sampling1": RandomOverSampler(random_state=42),
    "Sampling2": RandomUnderSampler(random_state=42),
    "Sampling3": SMOTE(random_state=42),
    "Sampling4": SMOTETomek(random_state=42),
    "Sampling5": None
}

# 5. Models
models = {
    "M1": LogisticRegression(max_iter=1000),
    "M2": DecisionTreeClassifier(),
    "M3": RandomForestClassifier(),
    "M4": SVC(),
    "M5": GaussianNB()
}

# 6. Results table
results = pd.DataFrame(index=models.keys(), columns=sampling_methods.keys())

# 7. Training & Evaluation
for X_train, X_test, y_train, y_test in samples:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    for s_name, sampler in sampling_methods.items():
        if sampler:
            X_res, y_res = sampler.fit_resample(X_train, y_train)
        else:
            X_res, y_res = X_train, y_train

        for m_name, model in models.items():
            model.fit(X_res, y_res)
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            results.loc[m_name, s_name] = round(acc * 100, 2)

# 8. Output
print("\nAccuracy Table:")
print(results)

print("\nBest Sampling Method for Each Model:")
print(results.astype(float).idxmax(axis=1))
