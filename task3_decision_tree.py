#task 3
# decision_tree

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Dataset
df = pd.read_csv("bank.csv", sep=';')
print("✅ Dataset loaded successfully!")
print(df.head())

# Encode categorical variables using one-hot encoding
df_encoded = pd.get_dummies(df, drop_first=True)

# Define Features and Target
X = df_encoded.drop("y_yes", axis=1)  # Target is 'y' (yes/no)
y = df_encoded["y_yes"]

# Split into Train and Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Initialize and Train the Decision Tree
clf = DecisionTreeClassifier(max_depth=4, random_state=42)
clf.fit(X_train, y_train)
print("✅ Model trained successfully!")

# Predict on Test Set
y_pred = clf.predict(X_test)

# Evaluation Metrics
print("\n🔍 Accuracy Score:", round(accuracy_score(y_test, y_pred), 4))
print("\n🧾 Classification Report:\n", classification_report(y_test, y_pred))
print("\n📊 Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Visualize the Decision Tree
fig, ax = plt.subplots(figsize=(12, 6))
plot_tree(clf,
          filled=True,
          feature_names=X.columns,
          class_names=["No", "Yes"],
          rounded=True,
          fontsize=10,
          ax=ax)

plt.title("Simplified Decision Tree - Madhura Lanjewar", fontsize=16)
plt.tight_layout()
plt.savefig("decision_tree.png")
plt.show()
#  Feature Importance Plot
importances = pd.Series(clf.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)[:10]  # Top 10

plt.figure(figsize=(10, 5))
sns.barplot(x=importances, y=importances.index, palette="Blues_d")
plt.title("Top 10 Important Features in Decision Tree")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=300, bbox_inches='tight')
plt.show()
