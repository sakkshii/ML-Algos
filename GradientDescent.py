import torch
import math 
import numpy as np
from sklearn.preprocessing import StandardScaler

X = np.array([[108, 3.0], [90, 3.3], [120, 4.0], [89, 3.1], [115, 3.8], [125, 4.0], [50, 2.9], [107,3.0], [110, 3.7]])
y=np.array([15,17,25,16,20,27,10,15,18]).reshape(1, -1)

XScale = StandardScaler()
X_scale = XScale.fit_transform(X)
YScale = StandardScaler()
y_scale = YScale.fit_transform(y)

#  first need to calculate dw = X.T * errors and db = np.sum(erros)/ no of rows 

class GradientDescent: 
    def __init__(self):
        self.w = None
        self.b = 0

    def fit(self, X_scale, y_scale, lr = 0.1, epochs = 50):
        rw , col = X_scale.shape

        self.w = np.zeros((col, 1))
        self.b = 0.0 

        for i in range(epochs):
            pred = X_scale @ self.w + self.b 
            error = pred - y_scale

            dw = (1/ rw) * X_scale.T @ error
            db = (1/ rw) * np.sum(error)

            self.w = self.w - lr * dw 
            self.b = self.b - lr* db 

        return self.w, self.b 
    
    def predict(self, X):
        x_arr = np.array(X).reshape(1, -1)
        x_sc = XScale.transform(x_arr)
        pred = x_sc @ self.w + self.b 
        out = YScale.inverse_transform(pred)
        return out[0][0]
    
gd = GradientDescent()
gd.fit(X_scale, y_scale)
res = gd.predict([108, 3.0])
print(res)


        