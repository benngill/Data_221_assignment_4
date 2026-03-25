from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()

X = data.data # feature matrix X
y = data.target # target vector y

print("Shape of X: ", X.shape)
print("Shape of y: ", y.shape)

zeroResults = 0
oneResults = 0
for i in y:
    if i==0: # tallies samples that have '0' result
        zeroResults = zeroResults + 1
    if i==1: # tallies samples that have '1' result
        oneResults = oneResults + 1
print(f"# of {data.target_names[0]} samples: {zeroResults}")
print(f"# of {data.target_names[1]} samples: {oneResults}")

'''
This dataset is slightly unbalanced, and the significance to classification models is that if the classes are too
unbalanced, then the model may simply bias towards the most common class and achieve a high accuracy with a very bad
model design. Thus, balancing classes for classification helps ensure that models are accurate and meaningful
'''
