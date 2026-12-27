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

y = np.array([[0],[1],[1],[0]],dtype='float')

n_x,n_h,n_y = 2,4,1

hidden = np.array([
    np.random.randn(4)
],dtype='float')

output = np.array([0],dtype='float')

w1 = np.random.randn(n_x,n_h) #(2,4)
w2 = np.random.randn(n_h,n_y) #(4,1)

b1 = np.zeros((1,n_h))
b2 = np.zeros((1,n_y))

lr = 0.1
print(w1.shape)
print(X.shape)

for epoch in range(1000):
    for example in X: #example is (1,2)
        Z1 = (example @ w1) + b1 #(1,4)
        a1 = relu(Z1)
        Z2 = (a1 @ w2) + b2
        a2 = sigmoid(Z2) #output
