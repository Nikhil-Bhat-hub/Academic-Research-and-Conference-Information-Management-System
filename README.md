# Meridian Banking

A small, full-stack banking operations demo built from the Banking Transaction and Financial Analysis System brief. It pairs a FastAPI backend and SQLite ledger with a single responsive HTML/CSS/JavaScript interface.

## Features

- Customer profiles, checking/savings/business accounts, and searchable transaction history.
- Atomic deposits, withdrawals, and transfers with account status, balance, amount, and duplicate-reference validation.
- Per-account CSV statements with a running balance.
- Pandas and NumPy daily/monthly/yearly transaction summaries.
- Review alerts for transactions at or above $10,000 and rapid activity (6 transactions in 10 minutes).
- A public-data panel that reads the latest available US 2-year and 10-year Treasury constant-maturity yields from FRED's public CSV download.
- Seeded example customers and transactions on first startup so the dashboard is populated immediately.

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. The app uses `data/banking.db` by default. Set `BANKING_DB_PATH` to use a different SQLite file.

## Deploy on Render

- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Health check path: `/api/health`

The demo uses SQLite and its local filesystem. A free web service does not provide durable disk storage, so treat its records as demo data that can reset during a redeploy. Use managed Postgres or a persistent disk before using the app for records that must be retained.

## Important scope

This is an educational demo with synthetic example people and balances. It is not connected to a bank, card network, or payment rail; it has no authentication or authorization layer and must not be used with real customer information or funds. Suspicious-transaction rules are illustrative review signals, not a compliance determination.

