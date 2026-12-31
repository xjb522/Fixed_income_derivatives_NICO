import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tidyfinance as td

# %% Download data

aktier = ["^IXIC", "^GSPC"]

DD = td.download_data(
    domain="stock_prices",
    symbols=aktier,
    start_date="2015-01-01",
    end_date="2025-01-01",
)

DD = pd.DataFrame(DD, columns=DD.columns)

DD = (
    DD.pivot(index="date", columns="symbol", values="close")
    .astype("float")
    .sort_index()
)

DD = DD.rename(columns={"^GSPC": "SP500", "^IXIC": "Nasdaq"})

# %% Logafkast

DD_log = np.log(DD).diff().dropna().iloc[-100:]

# %% Kovariansmatrix med Pandas og NumPy

DD_cov = DD_log.cov()

Co = np.cov(DD_log.T)

# %% Egen kovariansmatrix

X = DD_log.to_numpy()

n = X.shape[0]

means = np.mean(X, axis=0)

X_hat = X - means

Co_egen = (X_hat.T @ X_hat) / (n - 1)

# %% Egen korrelationsmatrix

std = np.sqrt(np.diag(Co_egen))

Corr_egen = Co_egen / np.outer(std, std)

# %% Kontrol

print("Kovariansmatrix korrekt:", np.allclose(Co, Co_egen))

print("Korrelationsmatrix korrekt:", np.allclose(DD_log.corr(), Corr_egen))

# %% Heatmap

plt.figure(figsize=(8, 6))

plt.imshow(Corr_egen, cmap="RdBu_r", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(range(len(DD_log.columns)), DD_log.columns)
plt.yticks(range(len(DD_log.columns)), DD_log.columns)

for i in range(len(Corr_egen)):
    for j in range(len(Corr_egen)):
        plt.text(
            j,
            i,
            f"{Corr_egen[i, j]:.3f}",
            ha="center",
            va="center",
            color="white" if abs(Corr_egen[i, j]) > 0.6 else "black",
        )

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()
