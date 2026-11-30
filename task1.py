import numpy as np
import matplotlib.pyplot as plt
import torch

np.random.seed(42)
torch.manual_seed(42)

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-8, 1 - 1e-8)
    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )

print("Softmax:", np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([[0], [1], [1], [0]], dtype=float)

def train_network(learning_rate, epochs=5000):
    rng = np.random.default_rng(42)

    W1 = rng.normal(0, 0.5, (2, 4))
    b1 = np.zeros((1, 4))

    W2 = rng.normal(0, 0.5, (4, 1))
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)

        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        loss = cross_entropy(y, a2)

        if not np.isfinite(loss):
            losses.append(np.nan)
            break

        losses.append(loss)

        dz2 = (a2 - y) / len(X)

        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * (z1 > 0)

        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        if max(np.max(np.abs(W1)), np.max(np.abs(W2))) > 1e6:
            break

    z1 = X @ W1 + b1
    a1 = relu(z1)
    predictions = sigmoid(a1 @ W2 + b2)

    return predictions, losses

predictions, losses = train_network(0.5)

print("\nXOR Predictions:")
print(np.round(predictions.flatten(), 2))

print("\nFinal Loss:", round(losses[-1], 6))

plt.figure(figsize=(8, 5))
plt.plot(losses)
plt.title("XOR Neural Network Loss Curve")
plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")
plt.grid()
plt.savefig("loss_curve.png")
plt.show()

print("\nLearning Rate Comparison")

for lr in [0.01, 0.5, 5]:
    pred, history = train_network(lr)
    valid_losses = [v for v in history if np.isfinite(v)]

    print(
        "Learning Rate:", lr,
        "| Final Loss:", round(valid_losses[-1], 6),
        "| Epochs:", len(history)
    )

w = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(2.0)
b = torch.tensor(0.0, requires_grad=True)
t = torch.tensor(10.0)

output = (w * x + b - t) ** 2
output.backward()

print("\nPyTorch Autograd:")
print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())

print("\nRegularization Techniques")

print("Dropout: Randomly disables neurons during training to reduce overfitting.")
print("BatchNorm: Normalizes layer inputs to stabilize and speed up training.")
print("Early Stopping: Stops training when validation performance stops improving.")

print("\nTask 1 Completed")