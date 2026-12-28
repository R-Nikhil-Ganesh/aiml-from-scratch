#stochastic gradient descent, using MSE for error
import numpy as np
def relu(n):
    return np.maximum(0,n)
def sigmoid(n):
    return (1/(1.0+np.exp(-n)))
X = np.array([
    [[1],[1]],
    [[1],[0]],
    [[0],[1]],
    [[0],[0]]
], dtype='float')
y = np.array([[0],[1],[1],[0]],dtype='float') #(4,1)

n_x,n_h,n_y = 2,4,1

hidden = np.array([
    np.random.randn(4)
],dtype='float')

output = np.array([0],dtype='float')

#as we're matrix multiplying weights and input, we've stumbled into the correct convention of (out * in)!
w1 = np.random.randn(n_h,n_x)*np.sqrt(2 / n_x) #(4,2), He initializtion
w2 = np.random.randn(n_y,n_h) #(1,4)

b1 = np.zeros((n_h,1))
b2 = np.zeros((n_y,1))

lr = 0.1
print(w1.shape)
print(X.shape)

for epoch in range(10000):
    for idx,example in enumerate(X): #example is (2,1)
        Z1 = (w1 @ example) + b1 #(4,2)@(2,1)=(4,1)
        a1 = relu(Z1)
        Z2 = (w2 @ a1) + b2 #(1,4)@(4,1)=(1,1)
        a2 = sigmoid(Z2) #output (1,1)
        loss = (a2 - y[idx]) ** 2
        da2 = 2*(a2-y[idx])
        dZ2 = da2 * a2 * (1-a2)
        dw2 = dZ2 @ a1.T
        db2 = dZ2
        dZ1 = (w2.T @ dZ2) * (Z1 > 0)
        dw1 = dZ1 @ example.T
        db1 = dZ1
        w2 -= lr * dw2
        b2 -= lr * db2
        w1 -= lr * dw1
        b1 -= lr * db1
for id,val in enumerate(X):
    Z1 = (w1 @ val) + b1
    a1 = relu(Z1)
    Z2 = (w2 @ a1) + b2
    a2 = sigmoid(Z2)
    print(a2)

""" sample output:
[[0.00571973]]
[[0.99332526]]
[[0.99336972]]
[[0.01820798]]
"""
