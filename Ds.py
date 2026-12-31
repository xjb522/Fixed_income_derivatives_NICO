import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import tidyfinance as td

aktier = ["^IXIC", "^GSPC"]

DD = td.download_data(
    domain="stock_prices",
    symbols=aktier,
    start_date="2015-01-01",
    end_date="2025-01-01",
)

name = DD.columns

DD = pd.DataFrame(DD, columns=name)

DD = pd.pivot(DD, index="date", columns="symbol", values="close").astype("float")


DD["return"] = DD["^IXIC"].diff()

DD = DD.sort_index()

DD["log"] = np.log(DD["^IXIC"])
DD["return_log"] = DD["log"].diff()

returns = DD["return"].dropna().tail(500)

# Annualiserede parametre
sigma = returns.std() * np.sqrt(252)
mean = returns.mean() * 252 + 0.5 * sigma**2

# Simulation
N = 252
T = 1

delta_T = T / N

S = [DD["log"].iloc[-1]]

for i in range(1000):
    epsilon = np.random.normal(0, 1)

    dW = np.sqrt(delta_T) * epsilon

    new = S[-1] + (mean - 0.5 * sigma**2) * delta_T + sigma * dW

    S.append(new)

samlet = np.concatenate((DD["log"].values, S[1:]))

plt.close()
plt.figure(figsize=(14, 7))
plt.plot(samlet)
plt.axvline(len(DD) - 1, color="red", linestyle="--")
plt.grid()
plt.show()


# %% hist non-log

plt.close()

plt.figure(figsize=(14, 7))

plt.hist(DD["return"], 100)

plt.legend(DD)

plt.show()

plt.grid()

# %%

plt.close()

plt.figure(figsize=(14, 7))

plt.hist(DD["return_log"], 100)

plt.legend(DD)

plt.show()

plt.grid()
