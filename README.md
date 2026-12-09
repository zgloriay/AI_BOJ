# AI BOJ

The BOJ project’s Home and Main Model pages, plus Historical Shocks and Possible Future Shocks. Every model result uses the same structural IS–LM solver. The historical reference uses 2000–2016, and the future reference uses 2024–2026 (through the latest available quarter, 2026 Q2). Save a Main Model scenario and optional schedule as a future baseline for your current session.

## Run locally
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, select this repository, branch `main`, and entry point `app.py`. The included data support the baseline without external credentials. See [JAPAN.md](JAPAN.md) for calibration and data details.

See [SCENARIOS.md](SCENARIOS.md) for equations, data and limitations. Run the checks with `python test_model.py` and `python -m unittest test_scenarios`.
