
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# EXPERIMENT 001: BINARY CLASSIFICATION
# Framework: PyTorch 2.11.0
# Hardware: CPU
# ==========================================

torch.manual_seed(42)

print("=" * 45)
print("  NEURAL NETWORK EXPERIMENT 001")
print("=" * 45)

# 1. GENERATE DATASET

def generate_data(samples):
    X = torch.rand(samples, 2) * 3 - 1.5

    # Points inside a circle belong to class 1.
    radius = torch.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2)

    y = (radius < 0.8).float().unsqueeze(1)

    return X, y


X_train, y_train = generate_data(2000)
X_test, y_test = generate_data(500)

dataset = TensorDataset(X_train, y_train)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)

print("\nDataset generated!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# 2. NEURAL NETWORK ARCHITECTURE

class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),

            nn.Linear(16, 16),
            nn.ReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.layers(x)


model = NeuralNetwork()

print("\nModel architecture:")
print(model)


# 3. LOSS FUNCTION AND OPTIMIZER

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


# 4. TRAINING LOOP

EPOCHS = 100

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for inputs, targets in loader:

        # Forward propagation
        predictions = model(inputs)

        # Calculate loss
        loss = criterion(predictions, targets)

        # Clear previous gradients
        optimizer.zero_grad()

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1:03}/{EPOCHS}] "
            f"Loss: {average_loss:.6f}"
        )


# 5. MODEL EVALUATION

model.eval()

with torch.no_grad():

    outputs = model(X_test)

    predictions = (outputs >= 0).float()

    accuracy = (
        (predictions == y_test).float().mean()
    ) * 100


print("\n" + "=" * 45)
print("             EVALUATION")
print("=" * 45)

print(f"Test accuracy: {accuracy.item():.2f}%")

# 6. TEST INDIVIDUAL PREDICTIONS

print("\nIndividual predictions:")

test_points = torch.tensor([
    [0.1, 0.2],
    [1.2, 1.2],
    [0.3, 0.4],
    [-1.0, 0.8]
])

with torch.no_grad():

    results = model(test_points)

    for point, result in zip(test_points, results):

        probability = torch.sigmoid(result).item()

        predicted_class = int(probability >= 0.5)

        print(
            f"Input: {point.tolist()} | "
            f"Class: {predicted_class} | "
            f"Confidence: {probability:.4f}"
        )


# 7. SAVE TRAINED MODEL

torch.save(model.state_dict(), "experiment_001.pth")

print("\nModel saved: experiment_001.pth")
print("Experiment completed successfully!")
