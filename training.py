import numpy as np
import pandas as pd
from collections import Counter
import seaborn as sns
import matplotlib.pyplot as plt
import re
import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split, KFold
import torch.utils.data as data
from glob import glob
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import scipy.stats as stats
from matplotlib.patches import Rectangle
from sklearn.linear_model import LinearRegression
import random


data_dir = "data_int"  
csv_files = sorted(glob(f"{data_dir}/Copy of sbj_*.csv"))

# Define constants
n_length = 20  # Length of each sample
n_feats = 4    # Number of features

def compute_AO20(df):
    df['AO20'] = np.nan
    max_power = df['Power'].max()
    max_indices = df.index[df['Power'] == max_power].tolist()

    for idx in max_indices:
        if idx + 19 < len(df):
            ao20_value = df.loc[idx:idx+19, 'Oxygen'].mean()
            df.loc[idx:idx+19, 'AO20'] = ao20_value
    return df

#data preprocessing
X_list, y_list = [], []
for file in csv_files:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    df = compute_AO20(df)
    valid_indices = df[df['AO20'].notnull()].index.tolist()
    for i in valid_indices:
        if i >= n_length - 1:
            sample = df.iloc[i - n_length + 1:i + 1][['Power', 'Cadence', 'HR', 'RF', 'Oxygen']].values
            label = df.loc[i, 'AO20']
            sample = sample[:, :-1]  # drop oxygen
            X_list.append(sample)
            y_list.append(label)

X = np.array(X_list)
y = np.array(y_list).reshape(-1, 1)

pct_test = 0.2
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=pct_test, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=pct_test, random_state=42)

# Standardize outputs
scaler_y = StandardScaler()
y_train = scaler_y.fit_transform(y_train)
y_val = scaler_y.transform(y_val)
y_test = scaler_y.transform(y_test)

# Standardize HR and RF only
num_samples, num_timesteps, num_features = X_train.shape
X_train_reshaped = X_train.reshape(-1, num_features)
X_val_reshaped = X_val.reshape(-1, num_features)
X_test_reshaped = X_test.reshape(-1, num_features)

scaler_X = StandardScaler()
X_train_reshaped[:, 2:4] = scaler_X.fit_transform(X_train_reshaped[:, 2:4])
X_val_reshaped[:, 2:4] = scaler_X.transform(X_val_reshaped[:, 2:4])
X_test_reshaped[:, 2:4] = scaler_X.transform(X_test_reshaped[:, 2:4])

X_train = X_train_reshaped.reshape(num_samples, num_timesteps, num_features)
X_val = X_val_reshaped.reshape(X_val.shape)
X_test = X_test_reshaped.reshape(X_test.shape)

# Torch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

#model definition
class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.2):
        super(LSTMClassifier, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.layer_norm(out)
        out = self.fc(out[:, -1, :])
        return out

# hyperparameter tuning
param_grid = {
    "learning_rate": [0.1, 0.01, 0.001, 0.0001],
    "hidden_size": [32, 64, 128],
    "num_layers": [1, 2, 3],
    "batch_size": [8, 16, 32],
    "optimizer": ["Adam", "RMSprop"]
}

def evaluate_params(params, X_train, y_train, k=5, num_epochs=50, patience=10):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    val_rmse_scores = []

    for train_index, val_index in kf.split(X_train):
        X_tr, X_val = X_train[train_index], X_train[val_index]
        y_tr, y_val = y_train[train_index], y_train[val_index]

        train_loader = data.DataLoader(
            data.TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                               torch.tensor(y_tr, dtype=torch.float32)),
            batch_size=params["batch_size"], shuffle=True
        )
        val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

        model = LSTMClassifier(X_train.shape[2], params["hidden_size"], params["num_layers"], 1)
        if params["optimizer"] == "Adam":
            optimizer = optim.Adam(model.parameters(), lr=params["learning_rate"])
        else:
            optimizer = optim.RMSprop(model.parameters(), lr=params["learning_rate"])
        criterion = nn.MSELoss()

        best_val_rmse = float("inf")
        patience_counter = 0

        for epoch in range(num_epochs):
            model.train()
            for X_batch, y_batch in train_loader:
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                y_val_pred = model(val_tensor)
                val_rmse = torch.sqrt(criterion(y_val_pred, y_val_tensor)).item()

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        val_rmse_scores.append(best_val_rmse)
    return np.mean(val_rmse_scores)

num_trials = 5
best_params = None
best_score = float("inf")

for i in range(num_trials):
    params = {
        "learning_rate": random.choice(param_grid["learning_rate"]),
        "hidden_size": random.choice(param_grid["hidden_size"]),
        "num_layers": random.choice(param_grid["num_layers"]),
        "batch_size": random.choice(param_grid["batch_size"]),
        "optimizer": random.choice(param_grid["optimizer"])
    }
    score = evaluate_params(params, X_train, y_train, k=5, num_epochs=80, patience=10)
    print(f"Trial {i+1}: {params}, CV RMSE = {score:.4f}")

    if score < best_score:
        best_score = score
        best_params = params

print("\nBest hyperparameters found:")
print(best_params)
print(f"Best CV RMSE: {best_score:.4f}")

# final training
batch_size = best_params["batch_size"]
train_loader = data.DataLoader(data.TensorDataset(X_train_tensor, y_train_tensor), shuffle=True, batch_size=batch_size)
val_loader = data.DataLoader(data.TensorDataset(X_val_tensor, y_val_tensor), shuffle=True, batch_size=batch_size)

model = LSTMClassifier(X.shape[2], best_params["hidden_size"], best_params["num_layers"], 1)
if best_params["optimizer"] == "Adam":
    optimizer = optim.Adam(model.parameters(), lr=best_params["learning_rate"])
else:
    optimizer = optim.RMSprop(model.parameters(), lr=best_params["learning_rate"])
criterion = nn.MSELoss()

num_epochs = 200
patience = 15
best_val_rmse = float("inf")
patience_counter = 0
lst_train_rmse, lst_val_rmse = [], []

for epoch in range(num_epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        y_train_pred = model(X_train_tensor)
        train_rmse = torch.sqrt(criterion(y_train_pred, y_train_tensor)).item()
        y_val_pred = model(X_val_tensor)
        val_rmse = torch.sqrt(criterion(y_val_pred, y_val_tensor)).item()

    lst_train_rmse.append(train_rmse)
    lst_val_rmse.append(val_rmse)

    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

# plots
# Training curve
plt.figure(figsize=(10, 5))
plt.plot(lst_train_rmse, label="Training RMSE")
plt.plot(lst_val_rmse, label="Validation RMSE")
plt.xlabel("Epoch")
plt.ylabel("RMSE")
plt.title("Training Curve")
plt.legend()
plt.grid(True)
plt.show()

# Predictions
model.eval()
with torch.no_grad():
    y_test_pred = model(X_test_tensor)
test_rmse = np.sqrt(criterion(y_test_pred, y_test_tensor))
print(f"Test RMSE: {test_rmse:.4f}")

# Inverse scaling
y_test_pred_np = y_test_pred.numpy().flatten()
y_test_np = y_test_tensor.numpy().flatten()
y_test_pred_original = scaler_y.inverse_transform(y_test_pred_np.reshape(-1, 1)).flatten()
y_test_original = scaler_y.inverse_transform(y_test_np.reshape(-1, 1)).flatten()

# Scatterplot
plt.figure(figsize=(8, 6))
plt.scatter(y_test_original, y_test_pred_original, alpha=0.5, label="Predictions")
plt.plot([min(y_test_original), max(y_test_original)],
         [min(y_test_original), max(y_test_original)],
         color='red', linestyle='dashed', label="Perfect Fit (y=x)")
plt.xlabel("Actual VO2 Max")
plt.ylabel("Predicted VO2 Max")
plt.title("Actual vs Predicted VO2 Max on Test Set")
plt.legend()
plt.show()

# R and R²
r_value, _ = stats.pearsonr(y_test_original, y_test_pred_original)
r_squared = r2_score(y_test_original, y_test_pred_original)
print(f"R Score: {r_value:.4f}")
print(f"R^2 Score: {r_squared:.4f}")

# MAPE
mape_lstm = mean_absolute_percentage_error(y_test_original, y_test_pred_original) * 100
print(f"LSTM MAPE: {mape_lstm:.2f}%")

# Residuals
residuals = y_test_original - y_test_pred_original
plt.figure(figsize=(8, 6))
plt.scatter(y_test_original, residuals, alpha=0.5)
plt.axhline(y=0, color='red', linestyle='dashed')
plt.xlabel("Actual VO2 Max")
plt.ylabel("Residual (Error)")
plt.title("Residual Plot (Actual vs. Prediction Error)")
plt.show()

# =============================
# Baseline: Linear Regression
# =============================
X_train_lr = X_train.reshape(X_train.shape[0], -1)
X_val_lr   = X_val.reshape(X_val.shape[0], -1)
X_test_lr  = X_test.reshape(X_test.shape[0], -1)

lr_model = LinearRegression()
lr_model.fit(X_train_lr, y_train)

y_test_pred_lr = lr_model.predict(X_test_lr)
y_test_pred_lr_original = scaler_y.inverse_transform(y_test_pred_lr.reshape(-1, 1)).flatten()
y_test_original = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

r2_lr = r2_score(y_test, y_test_pred_lr)
rmse_lr = np.sqrt(np.mean((y_test_pred_lr - y_test) ** 2))
mape_lr = mean_absolute_percentage_error(y_test_original, y_test_pred_lr_original) * 100

print(f"Linear Regression -> Test RMSE: {rmse_lr:.4f}, R²: {r2_lr:.4f}, MAPE: {mape_lr:.2f}%")
