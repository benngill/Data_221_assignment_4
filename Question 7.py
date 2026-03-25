from keras.src.utils import to_categorical
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import fashion_mnist
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# data loading
(x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

# data reshape for Conv2D
x_train = x_train.reshape(60000,28,28,1).astype('float32')/255.0
x_test = x_test.reshape(10000,28,28,1).astype('float32')/255.0

# One-hot encoding labels
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

# load already saved model
model = load_model('cnn_image_model.h5')

# prediction using model
model_prediction = model.predict(x_test)
neural_predictions = np.argmax(model_prediction, axis=1)
true_labels = np.argmax(y_test, axis=1)

confusion_matrix = confusion_matrix(true_labels, neural_predictions)
print(confusion_matrix)

# to understand the classifications where model is failing
class_names = [
    'T-shirt/top', # index 0
    'Trouser', # index 1
    'Pullover', # index 2
    'Dress', # index 3
    'Coat', # index 4
    'Sandal', # index 5
    'Shirt', # index 6
    'Sneaker', # index 7
    'Bag', # index 8
    'Ankle boot'] # index 9
misclassified_indices = np.where(neural_predictions != true_labels)[0]

plt.figure(figsize=(12, 5))

for i, j in enumerate(misclassified_indices[:3]):
    plt.subplot(1, 3, i + 1)

    # reshape the flattened/normalized data back to 28x28 for display
    plt.imshow(x_test[j].reshape(28, 28), cmap='gray')

    # get the text labels using list
    true_name = class_names[true_labels[j]]
    prediction_name = class_names[neural_predictions[j]]

    plt.title(f"True: {true_name}\nPrediction: {prediction_name}", color='orange')
    plt.axis('off')

plt.show()

'''
One pattern that appears in the results of the CNN is lower accuracy in identifying upper body items, particularly the
shirt. This is likely due to the fact that at a 28x28 resolution, there is no defining features that help it to
distinguish between a shirt and a coat, for example.

To make this model more accurate, we could use batch normalization, which would help minimize large weighted values that
may lower the overall generalizability of the model, thus increasing the accuracy of the model.
'''