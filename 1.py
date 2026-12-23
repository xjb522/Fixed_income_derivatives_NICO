import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tidyfinance as td

DD = td.download_data(
    domain="stock_prices",
    symbols="^IXIC",
    start_date="2015-01-01",
    end_date="2025-01-01",
)

name = DD.columns

DD = pd.DataFrame(DD, columns=name)

dd1 = pd.pivot(DD, index="date", columns="symbol", values="close")

print(dd1.isna().count())

dd1.dropna()

test = []

for i in np.linspace(1, 10):
    print(i)
    test += [2 + i]
    print(test)

print(test)


def simulate_sde(S0, drift, diffusion, T=1, N=252, seed=42):

    rng = np.random.default_rng(seed)

    dt = T / N
    t = np.linspace(0, T, N + 1)

    S = np.zeros(N + 1)
    S[0] = S0

    epsilon = rng.standard_normal(N)

    for i in range(N):
        mu = drift(t[i], S[i])
        g = diffusion(t[i], S[i])

        dW = np.sqrt(dt) * epsilon[i]

        S[i + 1] = S[i] + mu * dt + g * dW

    return t, S


drift_gbm = 10

diffusion = 24

drift_mean_reversion = 0.34

t, S_gbm = simulate_sde(100, drift_gbm, diffusion, T=5, N=1260)

t, S_mr = simulate_sde(100, drift_mean_reversion, diffusion, T=5, N=1260)

plt.figure(figsize=(12, 6))

plt.plot(t, S_gbm, label="GBM")
plt.plot(t, S_mr, label="Mean reversion")

plt.axhline(120, linestyle="--", color="black", label="Fundamental value")

plt.xlabel("Years")
plt.ylabel("Stock price")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
