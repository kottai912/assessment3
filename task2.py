
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

torch.manual_seed(42)
np.random.seed(42)

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

class CsvDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]

train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)
test_dataset = CsvDataset(X_test, y_test)

train_loader = DataLoader(
    train_dataset, batch_size=32, shuffle=True, drop_last=True
)

val_loader = DataLoader(
    val_dataset, batch_size=32, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=32, shuffle=False
)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)

model = MLP()

print("Total Parameters:", sum(p.numel() for p in model.parameters()))

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_accuracy = 0
best_model = copy.deepcopy(model.state_dict())
patience = 7
counter = 0

train_losses = []

for epoch in range(40):
    model.train()
    running_loss = 0

    for features, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)
    train_losses.append(average_loss)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in val_loader:
            outputs = model(features)
            predictions = (torch.sigmoid(outputs) >= 0.5).float()

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/40 "
        f"Train Loss: {average_loss:.4f} "
        f"Validation Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_model = copy.deepcopy(model.state_dict())
        counter = 0
    else:
        counter += 1

    if counter >= patience:
        print("Early Stopping")
        break

model.load_state_dict(best_model)

torch.save(model.state_dict(), "best_model.pth")

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for features, labels in test_loader:
        outputs = model(features)
        predictions = (torch.sigmoid(outputs) >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

test_accuracy = correct / total

new_model = MLP()
new_model.load_state_dict(
    torch.load("best_model.pth", weights_only=True)
)
new_model.eval()

correct = 0
total = 0

with torch.no_grad():
    for features, labels in test_loader:
        outputs = new_model(features)
        predictions = (torch.sigmoid(outputs) >= 0.5).float()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

reloaded_accuracy = correct / total

print("\nOriginal Model Accuracy:", round(test_accuracy, 4))
print("Reloaded Model Accuracy:", round(reloaded_accuracy, 4))
print("Accuracy Identical:", test_accuracy == reloaded_accuracy)

logistic_model = LogisticRegression(max_iter=2000)
logistic_model.fit(X_train, y_train)

sklearn_predictions = logistic_model.predict(X_test)
sklearn_accuracy = accuracy_score(y_test, sklearn_predictions)

print("\nScikit-learn Logistic Regression Accuracy:",
      round(sklearn_accuracy, 4))

print("\nTask 2 Completed")
