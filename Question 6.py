import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical

# data loading
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# data reshape for Conv2D
x_train = x_train.reshape(60000,28,28,1).astype('float32')/255.0
x_test = x_test.reshape(10000,28,28,1).astype('float32')/255.0

# One-hot encoding labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

tf.random.set_seed(42)
neural_network = Sequential([])
# create input layer (shape = # of features?)
input_layer = InputLayer(shape=(28,28,1))
neural_network.add(input_layer)

# create hidden layers
hidden_layer_conv2d = Conv2D(32, kernel_size=(3,3), activation='relu')
neural_network.add(hidden_layer_conv2d)
hidden_layer_maxpool2d = MaxPooling2D(pool_size=(2,2))
neural_network.add(hidden_layer_maxpool2d)
hidden_layer_flatten = Flatten()
neural_network.add(hidden_layer_flatten)

# create output layer
output_layer = Dense(10, activation='softmax')
neural_network.add(output_layer)
# compile neural network
neural_network.compile(loss='categorical_crossentropy', metrics=['accuracy'])

#training neural network
neural_network.fit(x_train, y_train, epochs=15)

#testing neural network
neural_test_results = neural_network.predict(x_test)

neural_predictions = np.argmax(neural_test_results, axis=1)
true_labels = np.argmax(y_test, axis=1)

neural_network.save('cnn_image_model.h5')

# accuracy of model
accuracy = accuracy_score(true_labels, neural_predictions)
print(f"Accuracy: {accuracy}")

'''
CNNs preserve spatial hierarchy. Fully connected networks flatten images into a 1D vector—losing the relationship 
between neighboring pixels, Comparatively, CNNs use filters to scan patterns. This makes them translation invariant, 
meaning they can recognize a feature regardless of where it appears in the frame.

The filters in the Conv2D layer learn to detect visual features such as horizontal/vertical edges, and textures. 
As these features pass through the network, they combine to represent "high-level" shapes specific to Fashion MNIST, 
such as the curve of a shoe sole or the outline of a handbag.
'''