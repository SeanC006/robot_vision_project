import torch
import torch.nn as nn
import torch.optim as optim
from model import DecisionNet

# ----------------------
# Data (your simple robot logic)
# ----------------------
X = torch.tensor([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
    [5.0],
    [8.0],
], dtype=torch.float32)

y = torch.tensor([0, 0, 1, 2, 2, 2], dtype=torch.long)

# ----------------------
# Model
# ----------------------
model = DecisionNet()

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# ----------------------
# Training loop
# ----------------------
for epoch in range(300):
    outputs = model(X)
    loss = loss_fn(outputs, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 30 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# ----------------------
# Save model
# ----------------------
torch.save(model.state_dict(), "models/decision_model.pth")
print("Model saved!")
