
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score

class DiabetesANN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_ann(
    X_train,
    y_train,
    X_val,
    y_val,
    lr: float = 1e-3,
    batch_size: int = 32,
    epochs: int = 100,
    seed: int = 42
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    train_loader = DataLoader(train_ds, batch_size = batch_size, shuffle = True)

    model = DiabetesANN(input_dim = X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = lr, weight_decay = 1e-4)

    best_val_f1 = -1.0
    best_weights = None

    X_val_t = torch.tensor(X_val, dtype = torch.float32, device = device)

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
            val_preds = (val_probs >= 0.5).astype(int)
            val_f1 = f1_score(y_val, val_preds, zero_division=0)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_weights = {
                    k: v.cpu().clone() for k, v in model.state_dict().items()
                }

    if best_weights is not None:
        model.load_state_dict(best_weights)

    return model, device

def predict_ann(model, device, X) -> list[int]:
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X, dtype = torch.float32, device = device)
        probs = torch.sigmoid(model(xt)).cpu().numpy()
        return (probs >= 0.5).astype(int)