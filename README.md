# Internship Data Analyst Project

This project analyzes trader behavior against the Fear & Greed Index and presents insights in a Streamlit dashboard.

## Files
- `dashboard.py`: Streamlit app for interactive analysis
- `internship-dataanalyst.ipynb`: Notebook for data preparation, analysis, and model training
- `historical_data.csv`: Raw historical trade data
- `fear_greed_index.csv`: Market sentiment data
- `daily_metrics.csv`: Daily aggregated metrics used by the dashboard
- `trader_archetypes.csv`: Clustered trader behavior profiles
- `model_features.csv`: Feature set used for prediction
- `pnl_predictor.pkl`: Trained model for next-day PnL bucket prediction

## Setup
1. Activate virtual environment:
   source .venv/bin/activate
2. Install required packages if needed:
   pip install streamlit pandas numpy plotly joblib scikit-learn==1.6.1

## Run Dashboard
streamlit run dashboard.py

Then open the local URL shown in the terminal (usually http://localhost:8501).
