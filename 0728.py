import numpy as np
import matplotlib.pyplot as plt

#生成数据
def generate_data():
    np.random.seed()  
    x = np.random.rand(100, 10)  
    w = np.random.rand(10, 1)   
    b=np.random.rand(1)  
    y = x @ w + b+np.random.normal(0, 0.1, (100, 1))  
    return x, y
class LinearRegression:
    def __init__(self,x,y):
        self.x=x
        self.y=y
        self.w=None
        self.b=None
    def solve(self,x,y):
        x=np.c_[self.x,np.ones((x.shape[0], 1))] 
        W=np.linalg.inv(x.T@x) @ x.T @ y
        self.w=W[:-1]
        self.b=W[-1]
        return self.w, self.b    
    def predict(self, x):
        return x @ self.w + self.b
    def r2_score(self, y_test, y_pred):
        res = np.sum((y_test - y_pred) ** 2)
        tot = np.sum((y_test - np.mean(y_test)) ** 2)
        return 1 - (res / tot)

x,y=generate_data()
x_train=x[:80]
y_train=y[:80]
x_test=x[80:]
y_test=y[80:]
linear=LinearRegression(x_train,y_train)
w, b = linear.solve(x_train, y_train)
y_pred = linear.predict(x_test)
r2 = linear.r2_score(y_test, y_pred)
print(f"w: {w.flatten()}, b: {b.flatten()}, R^2: {r2:.4f}")

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'k--', lw=2)  
plt.xlabel('true')
plt.ylabel('pred')
plt.title(f'true vs pred (R²={r2:.4f})')
plt.grid(True)
plt.show()