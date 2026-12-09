Deploy this fork's main branch with app.py as the Streamlit entry point. The checked-in data are sufficient for app startup. The app solves separate historical (2000–2016) and future (2024–2026 Q2) reference equilibria; structural rates are quarterly. Government spending and labor are taken from the selected quarter, and expected inflation from the prior quarter. Beta, eta, mu, and available hours are model assumptions. See [JAPAN.md](JAPAN.md) for data and scripts.

Local start: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.
