"""Train the Titanic decision tree and save it as model.joblib."""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
FEATURES = ["Pclass", "Sex", "Age", "Fare"]  # column order used by the app

df = pd.read_csv(URL)
X = df[FEATURES].copy()
X["Sex"] = X["Sex"].map({"male": 0, "female": 1})
y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
age_median = X_train["Age"].median()
X_train = X_train.fillna({"Age": age_median})
X_test = X_test.fillna({"Age": age_median})

model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.3f}")
joblib.dump(model, "model.joblib")
