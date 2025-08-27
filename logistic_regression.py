# This is the code for logistic regression from scratch
# This time I have decided that I won't even use numpy to truly test my skills

# Author: Ujjwal Poudel

import math
from math import exp
import random
import matplotlib.pyplot as plt

"""
Creating a sigmoid function for logistic regression
"""

def sigmoid(z):
	"""
	Calculates the value from sigmoid function, i.e. 1 / 1 + e ^ -z

	Args:
		z: A scalar output from regression

	Returns:
		y_pred: A list of  number between 0 - 1, also known as the probabilty,
	"""
	return (1 / (1 + exp(-z)))


"""
Creating a function which will randomize weights and bias
"""
def initilize_weights(feature_count):
	"""
	Randomizes weights and bias between 0 - 1

	Args:
		feature_count: Number of feature that input data has

	Returns:
		W: A list of weights between 0 - 1, for the number of features
		b: A scalar value
	"""
	W = []
	for i in range(feature_count):
		W.append(random.random())

	return W, random.random()


"""
Creating Logistic Regression
"""

def logistic_regression(X, W, b):
	"""
	Ouputs the prediction for training example in X

	Args:
		X: A list of the training example
		W: A list of the weights per feature
		b: A scalar value

	Returns:
		y_pred: A prediction from the logistic regression after going through sigmoid
	"""

	# Feature count
	feature_count = len(X)

	# The output without the sigmoid activation
	z = 0

	# Getting the output of the regression, without the sigmoid
	for i in range(feature_count):
		z += (W[i] * X[i])

	z += b

	# Calling the sigmoid function to get the output from the Z and returning it
	return sigmoid(z)


"""
Setting up the gradient descent to optimize the weights and bias
"""
def gradient_descent(X, y, W, b, alpha = 0.01, lambda_= 1, max_iter=1000):
	
	m = len(X)

	# Initial loss(Binary cross-entropy)
	loss_record = []
	
	for epoch in range(max_iter):

		# Initilizing loss = 0, for each epoch
		loss = 0

		for i in range(len(X)):
			z = sum(W[j] * X[i][j] for j in range(len(W))) + b
			y_pred = sigmoid(z)

			# The +1e-10 prevents log(0) errors
			loss += -((y[i]) * math.log(y_pred + 1e-10) + ((1 - y[i]) * math.log(1 - y_pred + 1e-10)))

			error = y_pred - y[i]

			# I want to regularize this
			for j in range(len(W)):
				# W[j] = W[j] * (1 - ((alpha * lambda_) / m)) - (alpha * (1 / m) * error * X[i][j])
				# Let me optimize this term
				# W[j] -= (alpha / m) * ((lambda_ * W[j]) + error * X[i][j])
				# Right now, I'm doing SGD(per sample update), I don't need to divide the alpha by m(only need to be done in batch GD)
				W[j] -= alpha * ((lambda_ * W[j]) + error * X[i][j])

			b = b - alpha * error

		# I do need to add the regularizer term in the loss
		regularizer = (lambda_ / (2 * m)) * sum(w**2 for w in range(len(W)))
		loss = loss + regularizer

		# Appending the loss and epoch number in the loss_record
		loss_record.append([loss, epoch])

	# I would like display loss vs epoch graph to see if my loss is going down
	epochs = [e[1] for e in loss_record]
	losses = [l[0] for l in loss_record]

	plt.plot(epochs, losses)
	plt.xlabel("Epoch")
	plt.ylabel("Loss")
	plt.title("Training Loss")
	plt.show()

	return W, b, loss_record



"""
For testing I am going to use pandas to load the dataset (breast cancer (wisconsin))
Note, I am using pandas to test the dataset, not build any model, I am only using pandas,
to load the data and do some feature engineering, cause it's easier, later on the code,
I convert the pandas dataframe into python list to do other calculation
"""
import pandas as pd

# The data has column name missing, so I will just give the column names myself
col_names = ['id', 'Clump_thickness', 'Uniformity_of_cell_size', 'Uniformity_of_cell_shape', 'Marginal_adhesion', 'Single_epithelial_cell_size', 'Bare_nuclei', 'Bland_chromatin', 'Normal_nucleoli', 'Mitoses', 'class']

df = pd.read_csv("breast_cancer.data", sep=',', names=col_names)

# print(df.head())

# Let's drop the id, cause it's not usefull
df.drop(['id'], axis=1, inplace=True)
# print("\nColumns")
# print(df.columns)

# print(df.head())

# # Let's check if we have any missing values
# print(df.count())

# Splitting the feature and target
y = df['class']
X = df.drop(['class'], axis=1)

# Looks like I still need to check the missing values
# print(y.nunique())
# print(X.nunique())

# checking if '?' is used as missing values
# print((X == '?').sum())

# Confirmation (Bare_nuclei has 16 missing values as '?'), let's replace by pd.NA
X = X.replace('?', pd.NA)
X = X.dropna()
y = y[X.index]

# print((X == '?').sum())


# And let's convert everything into float data type
X = X.astype(float)
y = y.astype(float)

# print(X.columns)
# print(X.shape)
# print(y.shape)

# Let's see the distribution of the data
# print(df.describe())

# I will just use rule of thumb here, since the data are between 1 - 10, I won't normalize it
# For now let's split the data into training and testing (~70 - 30 split)

X_train = X.iloc[:490, :]
y_train = y.iloc[:490]

X_test = X.iloc[490:, :]
y_test = y.iloc[490:]

# print(X_train.shape, y_train.shape)
# print(X_test.shape, y_test.shape)

# Finally let's map the 2 and 4 into 0 and 1
y_train = y_train.map({2 : 0, 4 : 1})
y_test = y_test.map({2 : 0, 4 : 1})

# And converting these to python list, so I can feed this into my logistic regression model
X_train = X_train.values.tolist()
y_train = y_train.values.tolist()

X_test = X_test.values.tolist()
y_test = y_test.values.tolist()


"""
Now it's the time to initilize the weights
"""
W, b = initilize_weights(len(X_train[0]))

# print(W, b)


"""
Let's run gradient descent and see how it will optimize the weights
"""

updated_W, updated_b, loss_record = gradient_descent(X_train, y_train, W, b, max_iter=15)
print(updated_W, updated_b)
# print(loss_record)

"""
Let's get the prediction for real data (I mean the test set)
"""

correct_output = 0
for i in range(len(y_test)):
	y_prediction = logistic_regression(X_test[i], updated_W, updated_b)
	y_prediction = 1 if y_prediction >= 0.5 else 0
	# print(f"for test {i+1} test data, y true is {y_test[i]} - y predicted is {y_prediction}")
	if y_prediction == y_test[i]:
		correct_output  += 1


# I want to calculate the accuracy on the test dataset
accuray = (correct_output / len(y_test)) * 100

print(f"accuray on test data: {accuray:.2f}% on epoch {loss_record[-1][-1]}")
