from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd

# data loading
data = load_breast_cancer()
feature_matrix = data.data
target_labels = data.target

# training split, 80/20 with stratification
features_train, features_test, labels_train, labels_test = (
    train_test_split(feature_matrix, target_labels, test_size=0.2,stratify=target_labels, random_state=42)) # 80/20 split

# model creation
decision_tree_classifier = DecisionTreeClassifier(criterion='entropy', min_samples_split=25, random_state=42)
decision_tree_classifier.fit(features_train, labels_train)

# model training accuracy
predicted_train = decision_tree_classifier.predict(features_train)
accuracy_training = accuracy_score(labels_train, predicted_train)
print(f"Training Accuracy: {accuracy_training*100}%")

# model test accuracy
predicted_test = decision_tree_classifier.predict(features_test)
accuracy_test = accuracy_score(labels_test, predicted_test)
print(f"Testing Accuracy: {accuracy_test*100}%")

importances = decision_tree_classifier.feature_importances_
feature_names = data.feature_names
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
print(feature_importance_df.sort_values(by='Importance', ascending=False)[:5])

'''
Model complexity can help manage overfitting, as it can be used to limit the models ability to fit itself exclusively
to the training data. That helps to ensure that the model can be more generalized to other data, increasing accuracy
Feature importance helps interpretability in that it quantifies how much each feature affects the target label.
'''

