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

DD_log = np.log(DD.values)

DD_log = pd.DataFrame(DD_log, columns=(["SP500", "Nvidia"]), index=DD.index).iloc[
    -100:-1
]

DD_cov = DD_log.cov()

means = [np.mean(DD_log["Nvidia"]), np.mean(DD_log["SP500"])]

Co = np.cov(DD_log.T)

X_hat = DD_log["Nvidia"] - means[0]

Y_hat = DD_log["SP500"] - means[1]

hat = np.array([X_hat, Y_hat])

Co_egen = (1 / (len(DD_log) - 1)) * (hat @ hat.T)

Corr = DD_log.corr()

plt.figure(figsize=(8, 6))

plt.imshow(Co, cmap="RdBu_r", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(range(len(Corr)), Corr.columns)
plt.yticks(range(len(Corr)), Corr.columns)

plt.title("Correlation Matrix")
plt.show()
