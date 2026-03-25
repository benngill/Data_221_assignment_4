from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer
from sklearn.metrics import accuracy_score
import pandas as pd

# data loading
data = load_breast_cancer()
feature_matrix = data.data
target_labels = data.target

# training split, 80/20 with stratification
features_train, features_test, labels_train, labels_test = (
    train_test_split(feature_matrix, target_labels, test_size=0.2,stratify=target_labels, random_state=42)) # 80/20 split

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

neural_train_results = neural_network.predict(features_train)
binary_neural_train_results = (neural_train_results > 0.5).astype(int) # turns % prediction into a 0/1 binary result

#testing neural network
neural_test_results = neural_network.predict(features_test)
binary_neural_test_results = (neural_test_results > 0.5).astype(int) # turns % prediction into a 0/1 binary result

# test accuracy of network
train_accuracy = accuracy_score(labels_train, binary_neural_train_results)
test_accuracy = accuracy_score(labels_test, binary_neural_test_results)

print(f"Train Accuracy: {train_accuracy}")
print(f"Test Accuracy: {test_accuracy}")

'''
Neural networks rely on proximity in their calculations, and part of what makes an effective network is minimizing the
loss function. By standardizing features, the loss is drastically reduced, and helps standardize numbers that may be 
highly weighted unstandardized due to different scales being used for those different features, which could dominate 
model predictions and reduce accuracy.

An epoch is an iteration through the training data, it is representative of how many times the model will run through
the data and adjust the weights of each neuron and layer to improve accuracy.
'''