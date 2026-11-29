# AIC Quant Model Competition 2027 — Developer & Participant Guide 🚀

Welcome to the **Aachen Investment Club (AIC) Quant Model Competition 2027**!

This repository contains the complete **Model Development Suite** for designing, training, testing, and submitting machine learning trading strategies on cryptocurrency USD-M perpetual futures data (sourced from Binance).

---

## 1. System Architecture

The competition is split into two cleanly separated layers:
1. **Developer Suite (This Repository)**: Open environment where developers ingest market data with `binance_data.py`, extract technical features, train machine learning models, test locally with `local_eval.py`, and submit.
2. **Cloud Evaluator (AWS Serverless Container)**: Evaluates active participant submissions weekly against unseen market data at near-zero compute cost using AWS Lambda, S3, and DynamoDB.

```
[Developer Suite]
  │
  ├─► 1. Market Data Ingest (tools/binance_data.py)
  ├─► 2. Feature Extraction (src/features/feature_engineering.py)
  ├─► 3. ML Model Training (src/training/train_baseline.py)
  ├─► 4. Local Out-of-Sample Backtesting (src/local_eval.py)
  │
  └─► 5. Upload Submission (tools/submit.py)
            │
            ▼
[AWS Serverless Infrastructure]
  │
  ├─► S3 Bucket:        aic-quant-model-competition-2027
  ├─► DynamoDB Table:   aic-quant-model-competition-2027-results
  ├─► Evaluator Lambda: aic-quant-model-competition-2027-evaluator
  └─► Weekly Cron:      EventBridge triggers weekly data ingest and async fan-out
```

---

## 2. Quickstart Workflow

### Step 1: Install Dependencies or Build Docker
```bash
# Option A: Local Python 3.11+ environment
pip install -r requirements.txt

# Option B: Docker environment
docker build -t trading-comp-env .
```

### Step 2: Download Market Data
Use `binance_data.py` to select your coin universe (limited to >= $10M median daily volume and listed for at least 6 months) and download historical 1m futures klines, funding rates, and book depth:
```bash
# 1. Select coins by daily volume band (min $10M) and listed for >= 6 months (180 days):
python tools/binance_data.py universe --n 20 --min-vol 10e6 --min-listed-days 180

# 2. Download historical data:
python tools/binance_data.py download --months 3 --types klines fundingRate
```

### Step 3: Train a Machine Learning Model
Run the baseline model trainer to compute technical features, train a model, and export artifacts directly to `submission/`:
```bash
python src/training/train_baseline.py
# Or inside Docker:
docker run --rm -v "${PWD}:/usr/src/app" trading-comp-env train-baseline
```
This generates:
- `submission/weights/model.json` (or `.joblib` / `.onnx`)
- `submission/metadata.json`
- `submission/submission.py`

### Step 4: Run Local Evaluation
Test your strategy against market data using the exact same evaluation logic as the cloud:
```bash
python src/local_eval.py
# Or inside Docker:
docker run --rm -v "${PWD}:/usr/src/app" trading-comp-env local-eval
```
Output:
```
=======================================================
          📊 LOCAL EVALUATION PERFORMANCE SUMMARY
=======================================================
  Annualized Sharpe Ratio :        1.8420
  Annualized Sortino Ratio:        2.3150
  Maximum Drawdown        :         4.12%
  Total Return            :        12.85%
  Net PnL                 :  $  12850.40
  Final Net Asset Value   :  $ 112850.40
-------------------------------------------------------
  Executed Trades Count   :           140
  Total Traded Volume     :  $ 9547638.71
  Total Fees Incurred     :  $    3819.06
=======================================================
```

---

## 3. How to Build Your Strategy

### The `submission/` Directory Contract
Your submission folder can contain both code and model weight artifacts:
```text
submission/
├── submission.py          # Strategy code implementing build_trader()
├── metadata.json          # Model type, features, hyperparameters
└── weights/               # Trained model files
    ├── model.onnx         # ONNX compiled weights (recommended)
    ├── model.joblib       # Scikit-learn / LightGBM serialized weights
    └── model.json         # Lightweight weight dictionary
```

### Strategy Template (`submission/submission.py`)
```python
from pricing.Market import Market
from pricing.Portfolio import Portfolio
from pricing.BaseStrategy import BaseStrategy
from features.feature_engineering import StreamingFeatureExtractor

class MLTrader(BaseStrategy):
    def __init__(self, universe=None, model_dir=None):
        super().__init__(universe=universe, model_dir=model_dir)
        self.extractor = StreamingFeatureExtractor(max_history=120)

    def load_model(self):
        # Load weights from self.model_dir / "weights/model.onnx"
        pass

    def on_quote(self, market: Market, portfolio: Portfolio):
        for product in self.universe:
            quote = market.get_quote(product)
            if not quote:
                continue
            self.extractor.update(product, quote["price"], quote.get("data", {}).get("volume", 0.0))
            
            # Predict trade signal (+1 BUY, -1 SELL, 0 FLAT)
            signal = self.predict_signal(product)
            if signal > 0:
                portfolio.buy(product, 10)
            elif signal < 0:
                portfolio.sell(product, 10)

def build_trader(universe=None, model_dir=None):
    return MLTrader(universe=universe, model_dir=model_dir)
```

### The `Market` and `Portfolio` Interface
* `market.universe`: List of tradable asset symbols.
* `market.get_quote(symbol)`: Returns latest price, timestep, and metadata dictionary.
* `market.get_spread(symbol)`: Returns latest spread rate (or None if not present).
* `portfolio.buy(product, quantity)`: Places buy order (enforces 10x leverage limit and trade costs).
* `portfolio.sell(product, quantity)`: Places sell / short order.
* `portfolio.cash`: Current unallocated cash balance.
* `portfolio.positions`: Dictionary of current quantities (`{symbol: int}`).
* `portfolio._net_asset_value()`: Cash + Market Value of open positions.

### Primary Evaluation Metric (Score)

Your submission is scored using the **Risk-Adjusted Daily Excess Return Ratio**, which replaces the simple Sharpe ratio as the primary competition metric:

$$\text{Score} = \frac{\text{average}(x_d)}{\text{std}(x_d)} \qquad x_d = R_d - n_d \cdot M_d$$

Where:
* $x_d$ = net excess return on day $d$
* $R_d$ = model's return on day $d$, after Binance fees ($0.05\%$) and spread
* $n_d$ = net position on day $d$ as a share of capital (longs minus shorts divided by NAV)
* $M_d$ = market return on day $d$ (simple average return across all eligible coins)
* $\text{average}(x_d)$ = mean of $x_d$ over all live evaluation days
* $\text{std}(x_d)$ = sample standard deviation of $x_d$ over all live evaluation days

This metric isolates pure **alpha** from broad crypto market beta: if a model holds an unhedged directional position during a market-wide rally or dump, $n_d \cdot M_d$ strips out the market drift, evaluating only the model's relative predictive skill and execution quality.

### Trade Cost Model
* **Binance Taker Fee**: **0.05%** per trade (`fee_rate = 0.0005`, standard fee without BNB discount).
* **Spread**: **Dynamic from quote** or default **2 bps** (`spread_rate = 0.0002`). Each trade incurs half-spread slippage per execution leg, crossing mid to ask on BUY and mid to bid on SELL.
* **Total Trade Cost**: `Binance Fee (0.05%) + Spread Cost`.

---

## 4. Submitting and Monitoring

### Submit Your Strategy
Set your credentials in your `.env` file or environment variables:
```bash
export AWS_REGION=eu-central-1
export SUBMISSIONS_BUCKET=aic-quant-model-competition-2027
export PARTICIPANT_ID=your_team_name
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
```

Run the submission tool (automatically runs pre-flight validation on your model before upload):
```bash
python tools/submit.py
# Or inside Docker:
docker run --rm --env-file .env -v "${PWD}:/usr/src/app" trading-comp-env submit
```

### Check Evaluation Status & Leaderboard
```bash
python tools/check_status.py <SUBMISSION_ID>
# Or inside Docker:
docker run --rm --env-file .env -v "${PWD}:/usr/src/app" trading-comp-env check-status <SUBMISSION_ID>
```

---

## 5. Cloud Infrastructure (`infra/`)

The `infra/` folder contains the cloud deployment setup:
* **`infra/evaluator_lambda/`**: AWS Lambda Docker container with pre-installed `onnxruntime`, `lightgbm`, `scikit-learn`, `pandas`, `numpy`, and `boto3`.
* **`infra/orchestrator_lambda/`**: Weekly EventBridge cron trigger that ingests the latest 7 days of Binance market data and fans out async evaluations.
* **`infra/terraform/`**: Infrastructure as Code definitions for S3, DynamoDB, ECR, IAM, and EventBridge.

See [infra/README.md](file:///home/user/projjects/quant-trading-competition-enhanced/infra/README.md) for full deployment instructions.
