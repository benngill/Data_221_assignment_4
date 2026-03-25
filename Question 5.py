from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer

from sklearn.metrics import confusion_matrix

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

decision_tree_results = decision_tree_classifier.predict(features_test)


"DIFFERENT MODEL"

# data standardization
scaler = StandardScaler()
features_train = scaler.fit_transform(features_train)
features_test = scaler.transform(features_test)

tf.random.set_seed(42)
neural_network = Sequential([])
# create input layer (shape = # of features?)
input_layer = InputLayer(shape=(30,))
neural_network.add(input_layer)
# create hidden layers
hidden_layer = Dense(50)
neural_network.add(hidden_layer)
hidden_layer2 = Dense(20)
neural_network.add(hidden_layer2)
# create output layer
output_layer = Dense(1, activation='sigmoid')
neural_network.add(output_layer)
# compile neural network
neural_network.compile(loss='binary_crossentropy')

#training neural network
neural_network.fit(features_train, labels_train, epochs=10)

#testing neural network
neural_test_results = neural_network.predict(features_test)
binary_neural_test_results = (neural_test_results > 0.5).astype(int) # turns % prediction into a 0/1 binary result

# test accuracy of network
neural_network_confusion_matrix = confusion_matrix(labels_test, binary_neural_test_results)
decision_tree_confusion_matrix = confusion_matrix(labels_test, decision_tree_results)
print(f"Neural Network: \n{neural_network_confusion_matrix}")
print(f"Decision Tree: \n{decision_tree_confusion_matrix}")

'''
Both of these models have quite good TP and TN results, however the decision tree appears to have less FN, which are 
incredibly important in disease diagnosis. If a patient is falsely diagnosed with breast cancer, they are not at
significant risk of harm or death. However if a patient is falsely cleared of breast cancer, they will likely face much
more significant risks including death. Essentially, we want the model that minimizes the number of breast cancer cases
that are untreated.

Decision Tree:
Advantage: Logic can be seen more clearly, thus feature weight is measurable and can be used to help people understand
their own risk factors more effectively.
Limitation: Model changes can be hard to choose, leading to potential overfitting or greedy design.

Neural Network:
Advantage: Can analyze none obvious relationships between features to find patterns that may be more significant than
any linear comparison. 
Limitation: Logic that is being used to return results is difficult to interpret, and thus hard to use to understand
what features are actually significant.
'''




