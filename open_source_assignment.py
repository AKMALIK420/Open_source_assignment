# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 2. Load Dataset
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = iris.target_names[iris.target]
df.head()

# 3. Data Exploration
print(df.info())
print(df.describe())
sns.pairplot(df, hue='species')
plt.show()

# 4. Preprocessing
X = df.drop('species', axis=1)
y = df['species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Train Models
models = {
 'Logistic Regression': LogisticRegression(max_iter=200),
 'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
 'KNN': KNeighborsClassifier(n_neighbors=5)
}

results = {}
for name, model in models.items():
 model.fit(X_train, y_train)
 y_pred = model.predict(X_test)
 acc = accuracy_score(y_test, y_pred)
 results[name] = acc
 print(f"\\n{name} Results:")
 print(classification_report(y_test, y_pred))
 print(confusion_matrix(y_test, y_pred))

# 6. Compare Results
for model, score in results.items():
 print(f"{model}: {score*100:.2f}% Accuracy")

best_model = max(results, key=results.get)
print(f"\\nBest Model: {best_model} with {results[best_model]*100:.2f}% accuracy")
