# Delta Hedging & Deep Hedging

Quantitative finance notebook implementing **Black-Scholes option pricing**, **implied volatility (IV) extraction**, **intraday delta hedging** on NIFTY futures and options data, and a **Deep Hedging** neural network trained to minimize **Conditional Value at Risk (CVaR)** on simulated price paths.

---

## Overview

The notebook ([`Delta Hedging.ipynb`](./Delta%20Hedging.ipynb)) walks through two main parts:

1. **Empirical Options Analysis & Black-Scholes Delta Hedging**
   - Loads intraday 1-minute market data (CSV) and extracts the underlying futures price (`S`) and option chains (`CE`/`PE` strikes).
   - Implements the **Black-Scholes** model (`price`, `delta`, `gamma`, `theta`) using `scipy.stats.norm`.
   - Solves for **Implied Volatility** via a bisection solver (`implied_volatility`) and visualizes the volatility smile and Greeks (`Delta`, `Gamma`, `Theta`) across strike prices.
   - Simulates minute-by-minute delta hedging for an at-the-money call option (`NIFTY2621025700CE`, strike `2570000`, `r = 0.05`) across 375 intraday intervals (`09:16:00`–`15:30:00`), computing terminal hedger P&L:

     $$\text{PL}_T(Z, S, \delta) = -Z(S_T) + (\delta \cdot S)_T - C_T(\delta)$$

2. **Deep Hedging with CVaR Loss (TensorFlow / Keras)**
   - Simulates **1,000 synthetic price paths** (375 time steps each) using **Geometric Brownian Motion (GBM)** calibrated from the initial market futures price (`mu = 0.05`, `sigma = 0.6`), split 80/20 into train and test sets.
   - Computes theoretical Black-Scholes prices and deltas along each simulated path.
   - Defines a step-by-step Keras hedging policy network (`deep_hedger_model`) that takes `[S_t, BS_delta_t, delta_{t-1}]` through a 32-unit `tanh` dense layer to output the next hedge ratio `delta_t`.
   - Trains the policy with a custom `tf.GradientTape` loop (`Adam`, `lr = 0.001`, `100` epochs, `batch_size = 32`) minimizing **5% CVaR (Expected Shortfall)** of terminal P&L.
   - Evaluates and compares **Deep Hedger** vs. **Black-Scholes Delta Hedger** on both train and test sets using P&L distribution histograms, Mean/Std P&L, **VaR (5%)**, and **CVaR (5%)**.

---

## Repository Structure

```text
Delta-Hedging/
├── Delta Hedging.ipynb   # Main Google Colab / Jupyter notebook
└── README.md             # Project documentation
```

---

## Requirements

- Python 3.8+
- `numpy`
- `pandas`
- `scipy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `tensorflow`

Install dependencies locally with:

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn tensorflow
```

---

## Getting Started

### Option 1: Google Colab (Default)
1. Open `Delta Hedging.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run the upload cell (`google.colab.files.upload()`) and select your intraday options & futures CSV file.
3. Run all cells sequentially.

### Option 2: Local Jupyter Notebook / JupyterLab
1. Clone the repository:
   ```bash
   git clone https://github.com/Sudhanva-BR/Delta-Hedging.git
   cd Delta-Hedging
   ```
2. Replace the Colab upload cells (`from google.colab import files`) with a direct local CSV load:
   ```python
   df_feb05 = pd.read_csv("path/to/your_data.csv")
   ```
3. Launch Jupyter and open `Delta Hedging.ipynb`:
   ```bash
   jupyter notebook "Delta Hedging.ipynb"
   ```

### Expected CSV Columns
The notebook expects intraday futures and options records containing:
- `date` — Trading date (e.g., `20260205`)
- `minute_end` — Bar timestamp in `HHMMSS` format (e.g., `110000`)
- `symbol` — Instrument symbol (`*FUT*` for futures, `*CE*` / `*PE*` for options)
- `last_trade_price` — Last traded price

---

## Notes & Limitations
- Transaction costs $C_T(\delta)$ are currently assumed to be zero in the hedging P&L calculation.
- Model inputs (`S_t`, `BS_delta_t`, `delta_{t-1}`) are passed directly at raw price scale in the current prototype; normalizing `S_t` (e.g., moneyness `S_t / K`) is a natural next improvement for neural network convergence.
