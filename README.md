


This documentation is for future developers of the "AI_Trader" iniative and originally founded by Benjamin Catic. 

** The documentation contains the following:

*  Project overview

*  Theory

*  Tokenization

*  Data pipeline

*  Model architecture

*  Training

*  Backtesting

*  Risk management

*  File structure

*  How to run each script

*  The results of v1

*  Limitations & next steps



AI Trader V1 – Token-Based Transformer Market Prediction System

(README Documentation)

Overview

V1 of this project implements a complete machine-learning pipeline to:

1. Convert raw price data into discrete “tokens” that represent movement categories.

2. Train a Transformer (LLM-style next-token predictor) to forecast the next price-movement token.

3. Convert predicted token distributions into expected value (EV) projections using real volatility + token boundaries.

4. Apply risk-managed backtesting on unseen market data.

This is a proof-of-concept system demonstrating that LLM-style sequence modeling can extract predictive structure from market price series.


-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

1. Core Idea of V1

* Markets are tokenized similar to text:

* Each 5m bar → assigned one of 11 movement tokens

* The model learns to predict the next token

* The token distribution gives a probability-weighted expected return

* The expected return becomes a trading signal

* A risk layer decides:
 * enter long
 * enter short
 * or stay flat
 * and how much exposure to take

Instead of predicting raw prices, the model predicts discrete states.
Instead of predicting direction only, the model predicts magnitude and direction.

This replicates how large language models handle text.

-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

2. Data Pipeline (End-to-End)

V1 uses BTC/USDT 5-minute data, downloaded from Binance API.

Pipeline Steps
:   (A) Download data → fetch_data.py
 Pulls historical data in batches from Binance.
 Saves raw candles as CSV: data/raw/btcusdt_5m.csv


:    (B) Token preparation → prep_tokens.py

This script:

1. Loads raw OHLCV candles

2. Computes standardized returns:
   percent return
   rolling volatility
   z-score of return

3. Computes volatility-adjusted boundaries for tokens using quantiles:
   1%, 5%, 15%, 30%, 45%, 55%, 70%, 85%, 95%, 99%

4. Assigns each candle a token_id ∈ {0…10}

5. Computes:
 * Range percentage
 * Body/range ratio (volatility measure)
 * Volume z-score

6. Saves processed dataset as:
   data/processed/btcusdt_tokens.csv
   data/processed/btcusdt_tokens_z_bounds.csv

(C) Sequence building → build_sequences.py

This converts tokenized candles into ML-ready sequences.

For each sample:
        * Input
          * last SEQ_LEN = 128 tokens
          * plus 5 auxiliary features per bar:
            * return
            * vol
            * body-range ratio
            * range%
            * volume z-score
      * Label:
         * the next token_id

This produces:
    X_tokens      shape (N, 128)
    X_features    shape (N, 128, 5)
    y_labels      shape (N,)

Saved as:
  data/processed/btcusdt_sequences.npz

-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

3. Model Architecture – TimeSeriesTransformer

Implemented in:
 models/transformer_model.py


This is a simplified GPT-like architecture:

** Inputs:

 * Token embeddings (like word embeddings)
 * Continuous feature embeddings (encoded through a linear projection)
 * Positional encodings

** Transformer layers:

 * Multi-head self attention
 * Feed-forward layers
 * Dropout
 * Layer norms

** Output:
 
 * Probability distribution over 11 tokens
 * Softmax vector of length 11
 * Used to compute:
     * EV_z (expected z-move)
     * max_prob (model confidence)
 
 The model is optimized with:
    * Cross-entropy loss
    * Adam optimizer
    * Learning-rate schedule
    * Mini-batch training
  
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

  4. Model Training – train_model.py
   
   Training pipeline:
     1. Loads the sequences dataset
     2. Splits:
        * 80% train
        * 10% validation
        * 10% test
     3. Trains for 10 epochs
     4. Monitors:
        * training loss
        * validation loss
        * validation accuracy
     5. Saves best checkpoint to: models/checkpoints/best_model_full.pt
   -------------------
   Final Training Results (V1)
    * Best val accuracy: ~16.8%
    * Final train_loss ≈ 2.1058
    * Final val_loss ≈ 2.1298

Note:
Random accuracy = 1/11 ≈ 9.1%
Model ≈ 16.8% → significantly above random baseline.

This proves detectable statistical edge in token prediction.
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

5. Backtest Engine – backtest.py
   
   The backtest applies the trained model to unseen data.

Core components:
* (A) Model inference → token distribution
  
  For each bar:
    * Compute:
       *  token logits
       *  softmax probabilities
       *  predicted token
       *  expected z-score (EV_z): EV_z = Σ p_i * midpoint_i
       *  model confidence: confidence = max(probabilities)

(B) Risk logic
  * Ignore low-confidence predictions
  * Ignore small EV_z signals
  * Use exposure sizing:
    * 30% → weak signal
    * 45% → moderate
    * 60% → strong
    * 75% → very strong

(C) Equity simulation
    With:
       * slippage
       * realistic fee: 0.03%
       * daily max drawdown protection
       * trade logs
       * exposure tracking
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
6. V1 Results Summary
   Latest risk-managed, selective backtest:
     === Backtest Summary (FULL model, stricter EV_z, risk-managed) ===
Initial equity:        1.0000
Final equity:          1.0056
Total return:          0.56%
Total test bars:       72567
Long trades:           285
Short trades:          196
Flat decisions:        72086
Trade frequency:       0.0066 trades per bar
Win rate:             61.33%
Avg trade PnL:        0.0142% (exposure-adjusted, pre-fee)
Std trade PnL:        0.0793%
Avg exposure:         43.41%
Max drawdown:         1.44%
Days traded:          253
Days halted by DD:    0
-----------------------------------
Interpretation
 * The model clearly captures non-random structure in price sequences.
 * After fees, the strategy is slightly profitable with tiny drawdown.
 * Strong risk-adjusted metrics but small net returns.
 * Pure 1-step prediction at 5m naturally struggles against trading fees.

V1 proves the architecture works and generates real, consistent predictive signals.
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
7. Limitations of V1
   V1 is intentionally simple to validate core feasibility.

   Limitations include:
     1. Only one timeframe (5m)
     2. Predicts next bar only → too short horizon
     3. Too many trades → fees dilute returns
     4. No multi-bar holding logic
     5. No higher-timeframe regime filter
     6. Exit logic is simplistic (1-bar hold)
     7. Tokens based only on z-returns (no trend context)
     8. Model is unidirectional: cannot look multiple bars ahead

These are exactly what V2 addresses.
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
8. Repository Structure
   ai_trader/
├── data/
│   ├── raw/
│   │   └── btcusdt_5m.csv
│   ├── processed/
│   │   ├── btcusdt_tokens.csv
│   │   ├── btcusdt_tokens_z_bounds.csv
│   │   └── btcusdt_sequences.npz
│
├── models/
│   ├── transformer_model.py
│   └── checkpoints/
│       └── best_model_full.pt
│
├── scripts/
│   ├── fetch_data.py
│   ├── prep_tokens.py
│   ├── build_sequences.py
│   ├── train_model.py
│   └── backtest.py
│
├── utils/
│   ├── data_utils.py
│   ├── token_utils.py
│   └── backtest_utils.py
│
└── README.md  (this file)
  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

9. How to Run V1 (Full Pipeline)
    
    Step 1: Download raw data
    python scripts/fetch_data.py
    
    Step 2: Convert candles to tokens
    python scripts/prep_tokens.py
    
    Step 3: Build sequences
    python scripts/build_sequences.py
    
    Step 4: Train the transformer
    python scripts/train_model.py

    Step 5: Backtest
    python scripts/backtest.py

-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
10. Summary of V1
    
    V1 is a fully working:
        * tokenization engine
        * transformer next-token predictor
        * expected value calculator
        * risk-managed backtester
    It demonstrates:
        * Real predictive power
        * Meaningful edge
        * Stable behavior
        * Clean code pipeline
But V1 trades too frequently, holds trades for too short, and relies entirely on 1-step predictions.

V2 will introduce:
     * Multi-timeframe prediction (4H & 15m)
     * Multi-timeframe alignment
     * Multi-step holding based on model confidence
     * Dynamic stop-loss / break-even / trailing stops
     * Sharper EV_z thresholds
     * Deeper transformer or better features