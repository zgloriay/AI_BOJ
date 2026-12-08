Deploy this fork's main branch with app.py as the Streamlit entry point. The checked-in data are sufficient for app startup. The app uses the 2026 Q1 calibration; rates are quarterly. Government spending and labor are taken from the selected quarter, and expected inflation from the prior quarter. Beta, eta, mu, and available hours are model assumptions. See [JAPAN.md](JAPAN.md) for data and scripts.

Local start: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.
