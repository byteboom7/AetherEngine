# AetherEngine

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![NSE India](https://img.shields.io/badge/Exchange-NSE%20India-orange.svg)](https://www.nseindia.com/)
[![Feed: DhanHQ L3](https://img.shields.io/badge/Feed-DhanHQ%2020--Depth-purple.svg)](https://dhanhq.co/)

**AetherEngine** is an institutional-grade, low-latency order book intelligence and automated paper execution platform for National Stock Exchange of India (NSE) equities. It streams DhanHQ's binary Level-3 (20-depth) market feed, computes 15 microstructural order book features in real time, and forecasts 3-second price drift using a walk-forward random forest.

The engine includes an interactive **Paper Trading Lab** web portal that simulates institutional intraday execution with full NSE transaction cost modeling (brokerage, STT, turnover charges, GST) and dynamic order book queue slippage.

> **Project Documentation & Executive Briefing:**
> - Detailed Quantitative Report: [`AetherEngine_Comprehensive_System_Report.pdf`](AetherEngine_Comprehensive_System_Report.pdf)
> - Slide Presentation: [`AetherEngine_Project_Presentation.pptx`](AetherEngine_Project_Presentation.pptx)

---

## Key System Highlights

* **Wire-Speed Binary Decoding:** Asynchronous parsing of Dhan's binary 20-depth packets (12-byte header + 20 × 16-byte bid/ask levels) in under 50 microseconds.
* **Continuous Feature Engine:** Extracts 15 normalized microstructure signals on every book change, including 3-tier depth band imbalances, micro-price offsets, and spread in basis points.
* **Large-Scale Multi-Day Validation:** Trained and empirically validated across **5 full NSE market sessions** (October 30 – November 6, 2026), capturing **7,103,671 real order book rows** across 40 liquid large-cap symbols.
* **RandomForest Model:** Multiclass random forest (DOWN, FLAT, UP; 250 depth-limited trees) trained with strict chronological expanding windows and label purging to eliminate lookahead bias.
* **Out-of-Sample Predictability (modest):** Walk-forward balanced accuracy of **45.3% to 46.6%** across the four test sessions (45.3% on the final, November 6 session) versus a 33.3% random baseline. At the default 0.75 confidence threshold the forest fires very rarely (0 to 54 LONG signals and 0 to 4 SHORT signals per session), because its averaged probabilities are compressed: on the final fold the 99.9th percentile of max(P(UP), P(DOWN)) is only 0.73 and no row exceeds 0.765.
* **Live Inference Latency:** Single-row `SignalPredictor` latency is about 0.88 ms median and 0.99 ms p99 (250 trees walked in Python/NumPy); `model.joblib` is 33.1 MB.
* **Friction-Aware Paper Broker:** Realistically penalizes taker orders with $\frac{1}{4}$ spread crossing costs, depth participation volume caps (50 bps), and strict NSE fee drag.

---

## Empirical Benchmark & Alpha Attribution

### Out-of-Sample Performance (November 6 Session, 1,144,477 Labeled Rows)

Model: RandomForest (250 trees, trained on the 5,597,230 earlier labelled rows with label purging). Balanced accuracy on this session is **0.453** (random guess 0.333). Per-session walk-forward balanced accuracy: 0.457 (Nov 2), 0.466 (Nov 3), 0.465 (Nov 4), 0.453 (Nov 6). Base rates in the test session: DOWN 16.9%, FLAT 65.8%, UP 17.3%, so a random LONG/SHORT signal would be right about 17% of the time.

**At the 0.75 threshold the model fires very rarely** (54 LONG and 3 SHORT signals on this session; 0 to 54 LONG and 0 to 4 SHORT per session across all folds), and no signals at all at 0.78 or 0.80. The sample at 0.75 is far too small to support a precision claim. Precision rises with the threshold, but the number of signals falls quickly.

| Probability Threshold | LONG Signals | LONG Precision | SHORT Signals | SHORT Precision |
| :--- | ---: | ---: | ---: | ---: |
| 0.50 | 141,674 | 31.0% | 117,124 | 32.1% |
| 0.55 | 81,669 | 33.9% | 68,716 | 35.2% |
| 0.60 | 42,787 | 37.1% | 34,256 | 38.4% |
| 0.65 | 17,598 | 40.4% | 12,874 | 44.4% |
| 0.70 | 4,136 | 43.6% | 2,678 | 51.0% |
| 0.72 | 1,533 | 46.4% | 806 | 53.3% |
| 0.75 | 54 | 57.4% | 3 | 0.0% (n=3) |
| 0.78 | 0 | - | 0 | - |
| 0.80 | 0 | - | 0 | - |

Precision is the share of signals whose realised 3-second label matched the signal direction (UP for LONG, DOWN for SHORT). The probabilities are compressed: on this session the 50th, 90th, 99th and 99.9th percentiles of max(P(UP), P(DOWN)) are 0.416, 0.572, 0.686 and 0.728, and the largest P(UP) is 0.765. Thresholds of 0.70 to 0.72 are where the forest produces a usable number of signals; none of these results has been tested against trading costs.

### Top Predictive Microstructure Features (Mean Impurity Decrease)

Importance is scikit-learn's `feature_importances_` (mean impurity decrease, normalised to sum to 100%) for the final model fitted on all 6,741,707 labelled rows.

| Feature | Microstructural Formulation | Importance |
| :--- | :--- | :--- |
| `band_1_imbalance` | Immediate Top-of-Book Depth Ratio: $(Q_{b1} - Q_{a1}) / (Q_{b1} + Q_{a1})$ | **24.3%** |
| `obi_l1` | Level-1 Order Book Imbalance | **17.6%** |
| `micro_offset_bps` | Weighted Micro-Price deviation from Mid-Price (bps) | **13.3%** |
| `spread_bps` | Bid-Ask Spread normalized by Mid-Price in Basis Points | **7.6%** |
| `bid_band_1` / `ask_band_1` | Resting volume in the nearest price band, per side | **5.0%** / **4.1%** |
| `obi_5` | 5-level Order Book Imbalance | **4.7%** |
| `band_2_imbalance` | Ticks 2–5 Consolidated Depth Imbalance Ratio | **4.4%** |
| *Remaining 7 features* | `band_3_imbalance`, `bid_band_3`, `bid_band_2`, `ask_band_2`, `obi_20`, `ask_band_3`, `spread` (2.1% to 3.1% each) | **18.8%** |

---

## System Architecture

```
                 ┌────────────────────────────────────────────────────────┐
                 │                DhanHQ WebSocket Feed                  │
                 │              (Binary 20-Depth L3 Packets)              │
                 └───────────────────────────┬────────────────────────────┘
                                             │
                                             ▼
                               ┌───────────────────────────┐
                               │     src.feed.binary_parser│
                               │  (Header + 20 Bid/Ask Px) │
                               └─────────────┬─────────────┘
                                             │
                                             ▼
                               ┌───────────────────────────┐
                               │  src.features.orderbook   │
                               │  (Latest 20 Depth Cache)  │
                               └─────────────┬─────────────┘
                                             │
                                             ▼
                               ┌───────────────────────────┐
                               │  src.features.calculator  │
                               │   (15 Microstructure Feats│
                               └──────┬─────────────┬──────┘
                                      │             │
                    ┌─────────────────┘             └──────────────────┐
                    ▼                                                  ▼
     ┌───────────────────────────────┐                  ┌───────────────────────────────┐
     │     src.pipeline.recorder     │                  │    src.inference.predictor    │
     │  (Atomic Compressed Parquet)  │                  │  (RandomForest Engine)        │
     └───────────────────────────────┘                  └──────────────┬────────────────┘
                                                                       │
                                        ┌──────────────────────────────┴──────────────────────────────┐
                                        ▼                                                             ▼
                         ┌─────────────────────────────┐                               ┌─────────────────────────────┐
                         │      Rich Live Dashboard    │                               │   src.paper.broker (Lab)    │
                         │   (Terminal Tick Monitor)   │                               │  (Web UI @ 127.0.0.1:8000)   │
                         └─────────────────────────────┘                               └─────────────────────────────┘
```

---

## Installation & Setup

### Prerequisites
* Python 3.11 or Python 3.12
* A Dhan trading account with **Data APIs** enabled ([dhanhq.co](https://dhanhq.co/))

### 1. Clone & Create Environment
```bash
git clone https://github.com/your-username/AetherEngine.git
cd AetherEngine

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt   # Optional: for tests & report building
```

### 2. Configure Credentials
Copy `.env.example` to `.env` and insert your ProfNITT API key, or your own Dhan credentials:
```bash
cp .env.example .env
```
Edit `.env`:
```ini
PROFNITT_API_KEY=pn_dhan_your_key_here
# or: DHAN_CLIENT_ID=... and DHAN_ACCESS_TOKEN=...

# Up to 50 instruments per connection
DHAN_INSTRUMENTS=NSE_EQ:1333,NSE_EQ:11536,NSE_EQ:1594,NSE_EQ:2885,NSE_EQ:10999,NSE_EQ:317,NSE_EQ:15083,NSE_EQ:1922
```

---

## Operating Modes & Usage

### 1. Record Live Market Data
Stream real-time 20-depth order books and write compressed Parquet batches during market hours (09:15 – 15:30 IST):
```bash
python -m src.main --record --data-dir data
```
* Partitions are organized chronologically: `data/<IST_DATE>/part-<recv_ns>.parquet`.
* Safe shutdown via `Ctrl+C` cleanly flushes memory buffers to disk.

#### Automatic daily collection
Set `PROFNITT_API_KEY` in `.env`, then collect one full session unattended:
```bash
python -m src.collect
```
It waits for 09:15 IST, fetches that day's Dhan token, records until 15:30 and exits. It reconnects with a fresh token if the feed stalls or rejects the session, and writes nothing on market holidays. Logs go to `logs/`.

On Windows, schedule it for every weekday at 09:05 (the PC clock must be on IST, and you must be signed in; a locked screen is fine):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\schedule_collector.ps1          # install or update
powershell -ExecutionPolicy Bypass -File scripts\schedule_collector.ps1 -Remove  # uninstall
```

### 2. Train the Model
Fit a walk-forward purged RandomForest model on recorded Parquet sessions:
```bash
python -m src.pipeline.trainer --data data --model model.joblib --signal-threshold 0.75
```
* `--horizon`: Forecast horizon in seconds (default `3.0` s).
* `--threshold-pct`: Minimum return threshold for UP/DOWN labels (default `0.01%`).
* `--split-time`: Intraday train/test split boundary when training on a single day (default `13:00` IST).

### 3. Run Live Engine with Signal Dashboard
Stream live data, evaluate predictions in real time, and display the Rich terminal monitor:
```bash
python -m src.main --model model.joblib --threshold 0.75 --focus NSE_EQ:11536
```
To run without the terminal dashboard (lowest latency for server deployments):
```bash
python -m src.main --model model.joblib --headless --log-file aether.log
```

### 4. Launch the Paper Trading Lab (Web Portal)
Launch the local web portal to test strategies with zero financial risk:
```bash
# Live paper trading + web portal
python -m src.main --portal --model model.joblib

# Offline replay mode (no Dhan credentials or market hours needed):
python -m src.main --portal --no-feed --data-dir data
```
Open **`http://127.0.0.1:8000`** in your browser.

---

## Paper Trading Lab Parameters

The paper broker enforces institutional market mechanics:

| Parameter | Default | Practical Purpose |
| :--- | :--- | :--- |
| **Starting Capital** | ₹1,00,000 | Initial simulated account equity |
| **Trade Size** | ₹50,000 | Capital deployed per entry |
| **Leverage** | 1× (up to 5×) | Position size capped at `capital × leverage` |
| **Signal Threshold** | 0.75 | Model probability required to trigger entry |
| **Time Exit** | 3.0 s | Force close position after $N$ seconds |
| **Exit on Opposite** | Enabled | Early exit when the model flips direction |
| **Dynamic Slippage** | Enabled | Taker orders walk the 20 levels; pays $\frac{1}{4}$ spread + queue impact |
| **NSE Charges** | Enabled | Brokerage (0.03% max ₹20), STT (0.025% on sells), NSE exchange charges (0.00297%), SEBI fees, GST |

---

## Deploying the Lab on Railway

The repo ships a `Dockerfile` and `railway.json` that host the **replay-only** Paper Trading Lab
(`--no-feed`). No Dhan credentials go to the server; visitors replay the recorded sessions in `data/`.

1. In Railway, create a project from this GitHub repo. It builds the `Dockerfile` automatically.
2. Under **Variables**, set `LAB_PASSWORD` (the whole portal sits behind basic auth: any username, this
   password). Optionally set `MAX_RUNNING` (experiments allowed at once, default 2).
3. Optional: add a **Volume** mounted at `/app/experiments` so experiment results survive redeploys.
4. Under **Settings → Networking**, click **Generate Domain** and open the URL.

One replay over all five sessions peaks at roughly 1.6 GB of RAM, so give the service at least 2 GB
(more if you raise `MAX_RUNNING`). `/healthz` is left open for Railway's health check.

---

## Directory Layout

```
AetherEngine/
├── src/
│   ├── feed/               # Binary WebSocket ingestion & packet unpacking
│   ├── features/           # Level-3 order book cache & 15 microstructure features
│   ├── inference/          # Low-latency RandomForest predictor
│   ├── pipeline/           # Parquet partition recorder & walk-forward trainer
│   ├── paper/              # Simulated broker, charge calculations, replay manager
│   ├── portal/             # FastAPI portal server & single-page HTML5 lab
│   └── main.py             # CLI entrypoint, asyncio loop, and Rich dashboard
├── tests/                  # Offline test suite (mock server, feature math, broker)
├── .env.example            # Template for Dhan credentials & symbol universe
├── .gitignore              # Clean rules (blocks credentials, parquets, pycache)
├── model.joblib            # Trained RandomForest model artifact (joblib)
├── pytest.ini              # Test runner configuration
├── requirements.txt        # Runtime dependencies
└── requirements-dev.txt    # Testing, linting, and report generation tools
```

---

## Testing & Quality Assurance

AetherEngine includes an offline test harness that verifies binary decoding, feature math, order book reconstruction, and simulated broker mechanics against hand-calculated synthetic markets:

```bash
# Run complete test suite
pytest -v

# Run fast unit tests (parser, client, features)
pytest -m "not slow"
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
