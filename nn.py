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

w1 = np.random.randn(n_h,n_x) #(4,2)
w2 = np.random.randn(n_y,n_h) #(1,4)

b1 = np.zeros((n_h,1))
b2 = np.zeros((n_y,1))

lr = 0.1
print(w1.shape)
print(X.shape)

for epoch in range(1000):
    for example in X: #example is (2,1)
        Z1 = (w1 @ example) + b1 #(4,1)
        a1 = relu(Z1)
        Z2 = (w2 @ a1) + b2
        a2 = sigmoid(Z2) #output
