from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# data loading
data = load_breast_cancer()
feature_matrix = data.data
target_labels = data.target

# training split, 80/20 with stratification
features_train, features_test, labels_train, labels_test = (
    train_test_split(feature_matrix, target_labels, test_size=0.2,stratify=target_labels, random_state=42)) # 80/20 split

# model creation
decision_tree_classifier = DecisionTreeClassifier(criterion='entropy')
decision_tree_classifier.fit(features_train, labels_train)

# model training accuracy
predicted_train = decision_tree_classifier.predict(features_train)
accuracy_training = accuracy_score(labels_train, predicted_train)
print(f"Training Accuracy: {accuracy_training*100}%")

# model test accuracy
predicted_test = decision_tree_classifier.predict(features_test)
accuracy_test = accuracy_score(labels_test, predicted_test)
print(f"Testing Accuracy: {accuracy_test*100}%")

'''
In decision trees, entropy represents how 'good' a partition is, with lower values representing better partitions,
aka partitions that create the most informative splitting of data.
The training data being 100% suggests that the model is overfitting, as model would have to be using
too many partitions to perfectly fit the training data
'''



