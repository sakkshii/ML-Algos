import numpy as np 

# create small dataset 
X = np.array([[108, 3.0], [90, 3.3], [120, 4.0], [89, 3.1], [115, 3.8], [125, 4.0], [50, 2.9], [107,3.0], [110, 3.7]])
y = np.array([15,17,25,16,20,27,10,15,18])

"""
# adding bias col
m = X.shape[0]
# stacks array togethor as colms side by side
X_b = np.c_[np.ones((m, 1)), X]
print(X_b.shape)
#  normal equstion --> w=( Xb * Xbt) -1 * Xt * y
w = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
#  w has two vals w and b 
print(f"Bias: {w[0]}\n Weight1: {w[1]}\n Weight 2:{w[2]}")

pred = X[0,0]*w[1] + X[0,1]* w[2] + w[0]
print(pred)

"""

class LinearRegression:

    def __init__(self):
        self.theta = None 
    
    def fit(self, X, y):
        m = X.shape[0]
        X_b = np.c_[np.ones((m, 1)), X]
        self.theta = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
        return self 
    
    def predict(self,X):
        x_b = np.c_[np.ones((X.shape[0], 1)), X]
        return x_b @ self.theta
    
lr = LinearRegression()
lr.fit(X, y)
pred = lr.predict(X[8].reshape(1,-1))
print("Prediction: ", pred)
    