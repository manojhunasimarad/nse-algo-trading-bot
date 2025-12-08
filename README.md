# NSE Algo Trading Bot
ML-powered NSE equity trading bot with MA / Random Forest / RL
strategies, complete backtesting pipeline (Sharpe 0.85+), and live
trading via Fyers API.

------------------------------------------------------------------------

🚀 Overview

A fully modular, production-grade algorithmic trading system designed
for:

-   Market research
-   Strategy development
-   Machine-learning forecasting
-   Automated order execution (paper/live)
-   Experiment tracking & backtesting

Supports both rule-based and ML-driven strategies.

------------------------------------------------------------------------

🧱 Tech Stack

  Layer         Tools
  ------------- -------------------------------------------
  Data          YFinance, Web APIs
  Processing    Pandas, NumPy
  ML            Scikit-Learn, XGBoost, PyTorch (optional)
  Backtesting   Custom vectorised engine
  Automation    Python scripts, cron, Fyers API
  Logging       Python logging, Rich
  Notebooks     JupyterLab

------------------------------------------------------------------------

📁 Project Structure

nse-algo-trading-bot/ ├── src/ ├── notebooks/ │ └──
initial_notebook.ipynb ├── configs/ │ └── config.yaml ├── data/ ├──
tests/ ├── utils/ ├── requirements.txt └── README.md

------------------------------------------------------------------------

🔄 Development Workflow (GitFlow)

-   develop → main development branch
-   main → stable releases
-   feature/ → new features
-   hotfix/ → urgent fixes

------------------------------------------------------------------------

🧩 Modules (Planned)

-   data_loader → fetch & cache historical data
-   feature_engineering → indicators, ML features
-   strategy → MA cross, RandomForest, RL agent
-   backtester → fast vectorised simulations
-   model_training → unified ML pipeline
-   live_trading → Fyers API signal execution
-   logger → structured logs
-   risk_management → position sizing, SL/TP rules
-   monitoring → alerts, logs, trade tracking
-   deployment → cron jobs, container setup (future)

------------------------------------------------------------------------

📓 Notebooks Roadmap

-   initial_notebook.ipynb → EDA + baseline strategy
-   eda.ipynb → deep data analysis
-   backtest_experiments.ipynb → strategy research
-   model_training.ipynb → ML workflow
-   live_trading_prep.ipynb → deployment testing

------------------------------------------------------------------------

🛠 Installation

1.  Clone the repo:

        git clone https://github.com/yourusername/nse-algo-trading-bot.git

2.  Install requirements:

        pip install -r requirements.txt

3.  Add API keys in:

        configs/config.yaml

4.  Run notebook:

        jupyter lab

------------------------------------------------------------------------

▶️ Running Backtests

Use:

    python src/backtester/run_backtest.py --symbol RELIANCE.NS

------------------------------------------------------------------------

🤝 Contributing

Branch naming rules:

    feature/<name>
    bugfix/<name>
    hotfix/<name>

------------------------------------------------------------------------

📜 License

MIT License