from sklearn.datasets import fetch_openml
import pandas as pd

titanic = fetch_openml('titanic', version=1, as_frame=True)
df = titanic.frame

print(df.head())
# STEP 2: Data exploration
print("Shape:", df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())
df = df[['survived', 'pclass', 'sex', 'age', 'fare', 'embarked']]
print(df.head())
# Fill missing values

df['age'] = df['age'].fillna(df['age'].median())
df['fare'] = df['fare'].fillna(df['fare'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# Check again
print(df.isnull().sum())
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
print(df.head())
df['embarked'] = df['embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print(df.head())
print(df.isnull().sum())
from sklearn.model_selection import train_test_split

# Features (input)
X = df.drop('survived', axis=1)

# Target (output)
y = df['survived']

print(X.head())
print(y.head())
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training size:", X_train.shape)
print("Testing size:", X_test.shape)
from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression(max_iter=200)

# Train model
model.fit(X_train, y_train)

print("Model training complete!")
y_pred = model.predict(X_test)

print(y_pred[:10])
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:\n", cm)