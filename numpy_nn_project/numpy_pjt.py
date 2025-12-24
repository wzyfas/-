import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

#矩阵乘法层
class Matmul:
    def __init__(self):
        self.mem = {}
        
    def forward(self, x, W):
        h = np.matmul(x, W)
        self.mem = {'x': x, 'W': W}
        return h
        
    def backward(self, grad_y):
        x = self.mem['x']
        W = self.mem['W']
        grad_x = np.matmul(grad_y, W.T)
        grad_W = np.matmul(x.T, grad_y)
        return grad_x, grad_W

#Relu激活层
class Relu:
    def __init__(self):
        self.mem = {}
        
    def forward(self, x):
        self.mem['x'] = x
        return np.where(x > 0, x, np.zeros_like(x))
        
    def backward(self, grad_y):
        x = self.mem['x']
        return (x > 0).astype(np.float32) * grad_y

#Softmax层
class Softmax:
    def __init__(self, epsilon=1e-12):
        self.epsilon = epsilon
        self.mem = {}
        
    def forward(self, x):
        x_exp = np.exp(x - np.max(x, axis=1, keepdims=True))  # 数值稳定
        denominator = np.sum(x_exp, axis=1, keepdims=True)
        out = x_exp / (denominator + self.epsilon)
        self.mem['out'] = out
        return out
        
    def backward(self, grad_y):
        s = self.mem['out']
        sisj = np.matmul(
            np.expand_dims(s, axis=2),
            np.expand_dims(s, axis=1)
        )
        grad_y_exp = np.expand_dims(grad_y, axis=1)
        tmp = np.matmul(grad_y_exp, sisj)
        tmp = np.squeeze(tmp, axis=1)
        softmax_grad = -tmp + grad_y * s
        return softmax_grad

#交叉熵损失层
class CrossEntropy:
    def __init__(self, epsilon=1e-12):
        self.epsilon = epsilon
        self.mem = {}
        
    def forward(self, x, labels):
        log_prob = np.log(x + self.epsilon)
        out = np.mean(np.sum(-log_prob * labels, axis=1))
        self.mem['x'] = x
        return out
        
    def backward(self, labels):
        x = self.mem['x']
        return -1.0 / (x + self.epsilon) * labels


#全连接神经网络模型
class NeuralNetwork:
    def __init__(self, input_size=784, hidden_size=100, output_size=10):
        self.W1 = np.random.normal(0, 0.1, size=[input_size + 1, hidden_size])
        self.W2 = np.random.normal(0, 0.1, size=[hidden_size, output_size])
        self.mul1 = Matmul()
        self.relu = Relu()
        self.mul2 = Matmul()
        self.softmax = Softmax()
        self.cross_entropy = CrossEntropy()
        
    def forward(self, x, labels=None):
        x = x.reshape(x.shape[0], -1)
        bias = np.ones(shape=[x.shape[0], 1])
        x_with_bias = np.concatenate([x, bias], axis=1)
        
        #第一层
        self.h1 = self.mul1.forward(x_with_bias, self.W1)
        self.h1_relu = self.relu.forward(self.h1)
        
        #第二层
        self.h2 = self.mul2.forward(self.h1_relu, self.W2)
        self.probs = self.softmax.forward(self.h2)
        
        #计算损失
        if labels is not None:
            self.loss = self.cross_entropy.forward(self.probs, labels)
        return self.probs
        
    def backward(self, labels):
        loss_grad = self.cross_entropy.backward(labels)
        h2_soft_grad = self.softmax.backward(loss_grad)
        h2_grad, self.W2_grad = self.mul2.backward(h2_soft_grad)
        h1_relu_grad = self.relu.backward(h2_grad)
        h1_grad, self.W1_grad = self.mul1.backward(h1_relu_grad)
        
    def update_weights(self, lr=1e-5):
        self.W1 -= lr * self.W1_grad
        self.W2 -= lr * self.W2_grad


#加载MNIST数据集
def load_mnist_data():
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0
 
    y_train_onehot = np.zeros((y_train.shape[0], 10))
    y_train_onehot[np.arange(y_train.shape[0]), y_train] = 1
    
    y_test_onehot = np.zeros((y_test.shape[0], 10))
    y_test_onehot[np.arange(y_test.shape[0]), y_test] = 1
    
    return (x_train, y_train_onehot), (x_test, y_test_onehot)

#计算准确率
def compute_accuracy(probs, labels):
    predictions = np.argmax(probs, axis=1)
    if labels.ndim > 1:
        truth = np.argmax(labels, axis=1)
    else:
        truth = labels
    return np.mean(predictions == truth)

#训练一个批次
def train_one_epoch(model, x_batch, y_batch, lr=1e-5):
    model.forward(x_batch, y_batch)
    loss = model.loss
    model.backward(y_batch)
    model.update_weights(lr)
    accuracy = compute_accuracy(model.probs, y_batch)
    return loss, accuracy

#测试模型
def test(model, x_test, y_test):
    probs = model.forward(x_test)
    loss = model.cross_entropy.forward(probs, y_test)
    accuracy = compute_accuracy(probs, y_test)
    return loss, accuracy


def main():
    print("开始训练Numpy全连接神经网络...")

    (x_train, y_train), (x_test, y_test) = load_mnist_data()
    print(f"训练集大小: {x_train.shape[0]}, 测试集大小: {x_test.shape[0]}")
    
    model = NeuralNetwork()
    #训练参数
    epochs = 50
    batch_size = 64
    learning_rate = 1e-3
    
    print(f"训练配置: {epochs}个epoch, 批次大小: {batch_size}, 学习率: {learning_rate}")
    print("-" * 60)

    for epoch in range(epochs):
        indices = np.random.permutation(x_train.shape[0])
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]
        
        epoch_losses = []
        epoch_accuracies = []

        for i in range(0, x_train.shape[0], batch_size):
            x_batch = x_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]
            
            loss, accuracy = train_one_epoch(model, x_batch, y_batch, learning_rate)
            epoch_losses.append(loss)
            epoch_accuracies.append(accuracy)
        
        avg_loss = np.mean(epoch_losses)
        avg_accuracy = np.mean(epoch_accuracies)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            test_loss, test_accuracy = test(model, x_test, y_test)
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {avg_loss:.4f} | "
                  f"Train Acc: {avg_accuracy:.4f} | "
                  f"Test Loss: {test_loss:.4f} | "
                  f"Test Acc: {test_accuracy:.4f}")
        else:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train Loss: {avg_loss:.4f} | "
                  f"Train Acc: {avg_accuracy:.4f}")
    
    final_loss, final_accuracy = test(model, x_test, y_test)
    print("\n" + "=" * 60)
    print(f"最终测试结果: 损失 = {final_loss:.4f}, 准确率 = {final_accuracy:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main() 