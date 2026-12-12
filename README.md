# Olive Export Advisor

Live app: https://olive-export-advisor.streamlit.app

An AI-assisted export market selection tool for olive oil (HS 1509) and table olives (HS 200570), built for a planned olive cooperative in Gemlik, Türkiye.

## What it does
- Uses UN Comtrade import data (2019–2025) for every reporting country: total imports and imports from Türkiye
- Groups markets into four segments with KMeans (giants, fast-growing, mature, open to Turkish products)
- Ranks markets with an attractiveness score (market size, 3-year growth, Türkiye's share)
- Forecasts 2026 imports with XGBoost (model selected by comparing 9 regressors, R² ≈ 0.95)
- An AI advisor (ChromaDB + OpenRouter LLM + gTTS) answers questions in Turkish or English, in text and speech

## Run locally
```bash
pip install -r requirements.txt
# create a .env file with: OPENROUTER_API_KEY=your_key
streamlit run app.py
```
On Streamlit Cloud, add `OPENROUTER_API_KEY` under App settings → Secrets.

## Data
`market_results.csv` is produced by the analysis notebook (EDA, clustering, model selection and forecast).

## Next steps
Other products (change the HS code), tariffs and distance as features, and a research paper.
