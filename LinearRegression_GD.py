import numpy as np 
from sklearn.preprocessing import StandardScaler

X = np.array([[108, 3.0], [90, 3.3], [120, 4.0], [89, 3.1], [115, 3.8], [125, 4.0], [50, 2.9], [107,3.0], [110, 3.7]])
y=np.array([15,17,25,16,20,27,10,15,18])

class LinearRegression:
  def __init__(self) -> None:
    self.w = None
    self.b = 0
    self.scaler_x = StandardScaler()
    self.scaler_y = StandardScaler()
  
  def fit(self, X, y, w, b):
    m, n = X.shape
    self.w = w
    self.b = b
    pred = X @ self.w + self.b 
    error = pred - y

    dw = (1/m) * X.T @ error
    db = (1/m) * np.sum(error)

    return dw, db

  def gradient_descent(self, X, y, lr, epochs):
    m, n = X.shape
    self.w = np.zeros(n)
    
    X = self.scaler_x.fit_transform(X)
    y = self.scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
    for i in range(epochs):

      dw, db = self.fit(X, y, self.w, self.b)
      self.w = self.w - lr * dw
      self.b = self.b - lr * db

    return self.w, self.b

  def predict(self, X):
    X= np.array(X)
    
    if X.ndim == 1:
        X = X.reshape(1, -1)
        
    X_scaled = self.scaler_x.transform(X)
    
    # 4. Calculate the raw prediction
    pred = X_scaled @ self.w + self.b
    
    # 5. Reverse the scaling on the output to make it readable
    readable_pred = self.scaler_y.inverse_transform(pred.reshape(-1, 1))
    
    return readable_pred.flatten()

lr = LinearRegression()
lr.gradient_descent(X, y, 0.01, 50)
pred = lr.predict([120, 4.0])
print(pred)
 

"""
scaleX = StandardScaler()
scaleY= StandardScaler()
X_Scale = scaleX.fit_transform(X)
y_Scale= scaleY.fit_transform(y.reshape(-1,1)).flatten()

# no of rows and n is features
m, n = X_Scale.shape

# initialize w and b to zero
w = np.zeros(n)
b=0

def predict(X_Scale,w,b):
    return X_Scale@w+b 

def comput_cost(X_Scale, y, w, b):
    m = X_Scale.shape[0]
    pred = predict(X_Scale,w,b)
    cost= ( 1/ (2 * m)) * np.sum((pred - y)**2)
    return cost 

print("Cost: ", comput_cost(X_Scale,y,w,b)) # Cost:  176.27777777777777

def comput_gradient(X_Scale,y,w,b):
    m = X_Scale.shape[0]
    pred = predict(X_Scale,w,b)
    error = pred-y

    dw= (1/m) * (X_Scale.T @ error)
    db = (1/m) * np.sum(error)

    return dw, db

dw, db =  comput_gradient(X_Scale, y, w, b)
print("dw and db ", dw, db  )

# update the w and b 
learning_rate = 0.01
w = w - learning_rate * dw 
b = b- learning_rate * db 
print(f"New values of w and b: {w} , {b}")
# need to scale the values 

def gradient_descent(X_Scale, y, learning_rate, epochs=1000):
    m,n = X_Scale.shape
    w= np.zeros(n)
    b=0
    cost_history=[]

    for i in range(epochs):
        dw,db = comput_gradient(X_Scale, y, w, b)
        w= w-learning_rate*dw
        b=b-learning_rate*db

        cost = comput_cost(X_Scale, y, w, b)
        cost_history.append(cost)

    print("w:", w)
    print("b", b)
    return cost_history[0:10] + cost_history[900:998]

print(f"Cost history: {gradient_descent(X_Scale, y_Scale, 0.01, 1000 )}")
"""