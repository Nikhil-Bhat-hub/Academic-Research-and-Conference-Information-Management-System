from __future__ import annotations

import asyncio
import csv
import io
import os
import secrets
import sqlite3
import threading
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
DB_PATH = Path(os.getenv("BANKING_DB_PATH", str(ROOT / "data" / "banking.db")))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_db_lock = threading.RLock()
_rates_lock = asyncio.Lock()
_rates_cache: dict | None = None
_rates_cached_at: datetime | None = None
_recent_transactions: deque[dict] = deque(maxlen=24)

RISK_LIMIT_CENTS = 1_000_000  # $10,000
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10,DGS2"


def get_db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


@contextmanager
def db_session():
    connection = get_db()
    try:
        yield connection
    except Exception:
        if connection.in_transaction:
            connection.rollback()
        raise
    finally:
        connection.close()


def now_utc() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def timestamp(value: datetime | None = None) -> str:
    return (value or now_utc()).isoformat().replace("+00:00", "Z")


def dollars_to_cents(value: Decimal | int | float | str) -> int:
    amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return int(amount * 100)


def money(cents: int | None) -> float:
    return round((cents or 0) / 100, 2)


def make_reference() -> str:
    return f"TX-{now_utc():%y%m%d}-{secrets.token_hex(3).upper()}"


def account_number(connection: sqlite3.Connection) -> str:
    while True:
        candidate = str(secrets.randbelow(9_000_000_000) + 1_000_000_000)
        if not connection.execute("SELECT 1 FROM accounts WHERE account_number = ?", (candidate,)).fetchone():
            return candidate


def init_db() -> None:
    with _db_lock, db_session() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_number TEXT NOT NULL UNIQUE,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                phone TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                account_number TEXT NOT NULL UNIQUE,
                customer_id INTEGER NOT NULL REFERENCES customers(id),
                account_type TEXT NOT NULL CHECK (account_type IN ('checking', 'savings', 'business')),
                balance_cents INTEGER NOT NULL DEFAULT 0 CHECK (balance_cents >= 0),
                status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'frozen', 'closed')),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_type TEXT NOT NULL CHECK (transaction_type IN ('deposit', 'withdrawal', 'transfer')),
                source_account_id INTEGER REFERENCES accounts(id),
                destination_account_id INTEGER REFERENCES accounts(id),
                amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
                reference TEXT NOT NULL UNIQUE,
                memo TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                risk_status TEXT NOT NULL DEFAULT 'clear' CHECK (risk_status IN ('clear', 'flagged', 'reviewed')),
                risk_reason TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_transactions_created ON transactions(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_transactions_source ON transactions(source_account_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_transactions_destination ON transactions(destination_account_id, created_at DESC);
            """
        )
        if connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] > 0:
            return
        seed_customers = [
            ("Maya Chen", "maya.chen@example.test", "+1 (212) 555-0182"),
            ("Theo Bennett", "theo.bennett@example.test", "+1 (212) 555-0134"),
            ("Amina Yusuf", "amina.yusuf@example.test", "+1 (212) 555-0196"),
            ("Luca Moretti", "luca.moretti@example.test", "+1 (212) 555-0117"),
            ("Nina Brooks", "nina.brooks@example.test", "+1 (212) 555-0163"),
            ("Elliot Park", "elliot.park@example.test", "+1 (212) 555-0151"),
        ]
        customer_ids: list[int] = []
        for index, (name, email, phone) in enumerate(seed_customers, start=1):
            cursor = connection.execute(
                "INSERT INTO customers(customer_number, full_name, email, phone, created_at) VALUES (?, ?, ?, ?, ?)",
                (f"CUS-{index:05d}", name, email, phone, timestamp(now_utc() - timedelta(days=250 - index * 12))),
            )
            customer_ids.append(cursor.lastrowid)

        seed_accounts = [
            ("1000002387", customer_ids[0], "checking", 2760032),
            ("1000008541", customer_ids[1], "savings", 5021018),
            ("1000024176", customer_ids[2], "business", 3140578),
            ("1000062194", customer_ids[3], "checking", 1288436),
            ("1000080052", customer_ids[4], "savings", 2060050),
            ("1000096648", customer_ids[5], "checking", 1875524),
            ("1000035872", customer_ids[0], "savings", 3418900),
        ]
        account_ids: list[int] = []
        for number, customer_id, kind, balance in seed_accounts:
            cursor = connection.execute(
                "INSERT INTO accounts(account_number, customer_id, account_type, balance_cents, created_at) VALUES (?, ?, ?, ?, ?)",
                (number, customer_id, kind, balance, timestamp(now_utc() - timedelta(days=180))),
            )
            account_ids.append(cursor.lastrowid)

        samples = [
            ("deposit", None, account_ids[0], 82500, "Payroll · Northstar Design", 1),
            ("withdrawal", account_ids[1], None, 12000, "Corner Market", 2),
            ("transfer", account_ids[0], account_ids[2], 45000, "Monthly rent", 3),
            ("deposit", None, account_ids[3], 245000, "Freelance invoice", 4),
            ("withdrawal", account_ids[4], None, 3899, "Blue Bottle Coffee", 5),
            ("transfer", account_ids[2], account_ids[1], 92500, "Equipment reimbursement", 6),
            ("deposit", None, account_ids[5], 146500, "Client payment", 7),
            ("withdrawal", account_ids[0], None, 7210, "Juniper Grocery", 8),
            ("transfer", account_ids[3], account_ids[4], 18750, "Shared utilities", 9),
            ("deposit", None, account_ids[1], 320000, "Quarterly bonus", 10),
            ("withdrawal", account_ids[5], None, 2849, "Metro Transit", 11),
            ("transfer", account_ids[4], account_ids[0], 27500, "Dinner split", 12),
            ("deposit", None, account_ids[2], 1280000, "Commercial settlement", 13),
        ]
        for index, (kind, source, destination, cents, memo, days_ago) in enumerate(samples, start=1):
            created = now_utc() - timedelta(days=days_ago, hours=(index * 3) % 18, minutes=index * 7)
            risk = "flagged" if cents >= RISK_LIMIT_CENTS else "clear"
            reason = "Large transaction — review required" if risk == "flagged" else ""
            connection.execute(
                """INSERT INTO transactions(transaction_type, source_account_id, destination_account_id,
                   amount_cents, reference, memo, created_at, risk_status, risk_reason)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (kind, source, destination, cents, f"TX-DEMO-{index:04d}", memo, timestamp(created), risk, reason),
            )

        # A short, synthetic sequence gives the risk view a realistic velocity example.
        for index in range(6):
            created = now_utc() - timedelta(minutes=9 - index)
            cursor = connection.execute(
                """INSERT INTO transactions(transaction_type, source_account_id, destination_account_id,
                   amount_cents, reference, memo, created_at) VALUES ('withdrawal', ?, NULL, ?, ?, ?, ?)""",
                (account_ids[5], 7500 + index * 100, f"TX-DEMO-R{index:03d}", "Repeated card withdrawal", timestamp(created)),
            )
            if index == 5:
                connection.execute(
                    "UPDATE transactions SET risk_status = 'flagged', risk_reason = ? WHERE id = ?",
                    ("High velocity — 6 transactions in 10 minutes", cursor.lastrowid),
                )


class CustomerInput(BaseModel):
    full_name: str = Field(min_length=2, max_length=90)
    email: str = Field(min_length=6, max_length=120)
    phone: str = Field(min_length=7, max_length=32)

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str) -> str:
        value = value.strip().lower()
        if value.count("@") != 1 or "." not in value.rsplit("@", 1)[-1]:
            raise ValueError("Enter a valid email address")
        return value

    @field_validator("full_name", "phone")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return " ".join(value.split())


class AccountInput(BaseModel):
    customer_id: int = Field(gt=0)
    account_type: Literal["checking", "savings", "business"]
    opening_balance: Decimal = Field(default=Decimal("0"), ge=0, max_digits=12, decimal_places=2)
    account_number: str | None = Field(default=None, pattern=r"^[0-9]{10}$")


class TransactionInput(BaseModel):
    transaction_type: Literal["deposit", "withdrawal", "transfer"]
    source_account_id: int | None = None
    destination_account_id: int | None = None
    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    reference: str | None = Field(default=None, pattern=r"^[A-Za-z0-9-]{6,32}$")
    memo: str = Field(default="", max_length=140)

    @model_validator(mode="after")
    def correct_accounts(self) -> "TransactionInput":
        if self.transaction_type == "deposit":
            if self.destination_account_id is None:
                raise ValueError("Choose the account receiving the deposit")
            if self.source_account_id is not None:
                raise ValueError("A deposit cannot have a source account")
        elif self.transaction_type == "withdrawal":
            if self.source_account_id is None:
                raise ValueError("Choose the account for the withdrawal")
            if self.destination_account_id is not None:
                raise ValueError("A withdrawal cannot have a destination account")
        else:
            if self.source_account_id is None or self.destination_account_id is None:
                raise ValueError("Choose both accounts for the transfer")
            if self.source_account_id == self.destination_account_id:
                raise ValueError("A transfer needs two different accounts")
        if self.memo:
            self.memo = " ".join(self.memo.split())
        return self


def account_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["balance"] = money(item.pop("balance_cents"))
    return item


def transaction_dict(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["amount"] = money(item.pop("amount_cents"))
    return item


def record_transaction(
    connection: sqlite3.Connection,
    kind: str,
    source_id: int | None,
    destination_id: int | None,
    cents: int,
    reference: str,
    memo: str,
) -> sqlite3.Row:
    created = timestamp()
    reason = "Large transaction — review required" if cents >= RISK_LIMIT_CENTS else ""
    risk = "flagged" if reason else "clear"
    cursor = connection.execute(
        """INSERT INTO transactions(transaction_type, source_account_id, destination_account_id,
           amount_cents, reference, memo, created_at, risk_status, risk_reason)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (kind, source_id, destination_id, cents, reference, memo, created, risk, reason),
    )
    involved = [account_id for account_id in (source_id, destination_id) if account_id]
    since = timestamp(now_utc() - timedelta(minutes=10))
    for account_id in involved:
        count = connection.execute(
            """SELECT COUNT(*) FROM transactions WHERE created_at >= ?
               AND (source_account_id = ? OR destination_account_id = ?)""",
            (since, account_id, account_id),
        ).fetchone()[0]
        if count >= 6:
            risk = "flagged"
            velocity_reason = f"High velocity — {count} transactions in 10 minutes"
            connection.execute(
                "UPDATE transactions SET risk_status = 'flagged', risk_reason = ? WHERE id = ? AND risk_status = 'clear'",
                (velocity_reason, cursor.lastrowid),
            )
            break
    row = connection.execute("SELECT * FROM transactions WHERE id = ?", (cursor.lastrowid,)).fetchone()
    _recent_transactions.appendleft(transaction_dict(row))
    return row


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Meridian Banking", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    with db_session() as connection:
        connection.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.get("/api/dashboard")
def dashboard() -> dict:
    with db_session() as connection:
        totals = connection.execute(
            """SELECT COUNT(*) AS account_count, COALESCE(SUM(balance_cents),0) AS balance_cents
               FROM accounts WHERE status = 'active'"""
        ).fetchone()
        customer_count = connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        tx_count = connection.execute(
            "SELECT COUNT(*) FROM transactions WHERE created_at >= ?",
            (timestamp(now_utc() - timedelta(days=30)),),
        ).fetchone()[0]
        alert_count = connection.execute("SELECT COUNT(*) FROM transactions WHERE risk_status = 'flagged'").fetchone()[0]
        recent = connection.execute(
            """SELECT t.*, COALESCE(c.full_name, 'External') AS customer_name,
               COALESCE(src.account_number, dst.account_number, '—') AS account_number
               FROM transactions t LEFT JOIN accounts src ON src.id=t.source_account_id
               LEFT JOIN accounts dst ON dst.id=t.destination_account_id
               LEFT JOIN customers c ON c.id=COALESCE(src.customer_id, dst.customer_id)
               ORDER BY t.created_at DESC, t.id DESC LIMIT 8"""
        ).fetchall()
        transactions = [transaction_dict(row) | {"customer_name": row["customer_name"], "account_number": row["account_number"]} for row in recent]
    return {
        "total_balance": money(totals["balance_cents"]),
        "account_count": totals["account_count"],
        "customer_count": customer_count,
        "transactions_30d": tx_count,
        "open_alerts": alert_count,
        "recent_transactions": transactions,
    }


@app.get("/api/customers")
def customers(search: str = Query(default="", max_length=80)) -> dict:
    pattern = f"%{search.strip()}%"
    with db_session() as connection:
        rows = connection.execute(
            """SELECT c.*, COUNT(a.id) AS account_count, COALESCE(SUM(a.balance_cents),0) AS balance_cents
               FROM customers c LEFT JOIN accounts a ON a.customer_id=c.id
               WHERE c.full_name LIKE ? OR c.customer_number LIKE ? OR c.email LIKE ?
               GROUP BY c.id ORDER BY c.full_name""",
            (pattern, pattern, pattern),
        ).fetchall()
    return {"items": [dict(row) | {"balance": money(row["balance_cents"])} for row in rows]}


@app.post("/api/customers", status_code=201)
def create_customer(body: CustomerInput) -> dict:
    with db_session() as connection:
        try:
            cursor = connection.execute(
                "INSERT INTO customers(customer_number, full_name, email, phone, created_at) VALUES (?, ?, ?, ?, ?)",
                (f"CUS-{secrets.token_hex(3).upper()}", body.full_name, body.email, body.phone, timestamp()),
            )
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "A customer with this email already exists") from error
        row = connection.execute("SELECT * FROM customers WHERE id = ?", (cursor.lastrowid,)).fetchone()
    return dict(row)


@app.get("/api/accounts")
def accounts(search: str = Query(default="", max_length=80)) -> dict:
    pattern = f"%{search.strip()}%"
    with db_session() as connection:
        rows = connection.execute(
            """SELECT a.*, c.full_name, c.customer_number FROM accounts a JOIN customers c ON c.id=a.customer_id
               WHERE a.account_number LIKE ? OR c.full_name LIKE ? OR a.account_type LIKE ?
               ORDER BY c.full_name, a.account_type""",
            (pattern, pattern, pattern),
        ).fetchall()
    return {"items": [account_dict(row) for row in rows]}


@app.post("/api/accounts", status_code=201)
def create_account(body: AccountInput) -> dict:
    cents = dollars_to_cents(body.opening_balance)
    with db_session() as connection:
        if not connection.execute("SELECT 1 FROM customers WHERE id = ?", (body.customer_id,)).fetchone():
            raise HTTPException(404, "Customer not found")
        try:
            cursor = connection.execute(
                """INSERT INTO accounts(account_number, customer_id, account_type, balance_cents, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (body.account_number or account_number(connection), body.customer_id, body.account_type, cents, timestamp()),
            )
        except sqlite3.IntegrityError as error:
            raise HTTPException(409, "That account number is already in use") from error
        row = connection.execute(
            """SELECT a.*, c.full_name, c.customer_number FROM accounts a JOIN customers c ON c.id=a.customer_id WHERE a.id=?""",
            (cursor.lastrowid,),
        ).fetchone()
    return account_dict(row)


@app.get("/api/transactions")
def transactions(
    search: str = Query(default="", max_length=80),
    transaction_type: Literal["all", "deposit", "withdrawal", "transfer"] = "all",
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    pattern = f"%{search.strip()}%"
    where_type = "" if transaction_type == "all" else "AND t.transaction_type = ?"
    params: list = [pattern, pattern, pattern]
    if transaction_type != "all":
        params.append(transaction_type)
    params.append(limit)
    with db_session() as connection:
        rows = connection.execute(
            f"""SELECT t.*, COALESCE(c.full_name, 'External') AS customer_name,
               COALESCE(src.account_number, dst.account_number, '—') AS account_number
               FROM transactions t LEFT JOIN accounts src ON src.id=t.source_account_id
               LEFT JOIN accounts dst ON dst.id=t.destination_account_id
               LEFT JOIN customers c ON c.id=COALESCE(src.customer_id, dst.customer_id)
               WHERE (t.reference LIKE ? OR t.memo LIKE ? OR c.full_name LIKE ?) {where_type}
               ORDER BY t.created_at DESC, t.id DESC LIMIT ?""",
            params,
        ).fetchall()
    return {"items": [transaction_dict(row) | {"customer_name": row["customer_name"], "account_number": row["account_number"]} for row in rows]}


@app.post("/api/transactions", status_code=201)
def create_transaction(body: TransactionInput) -> dict:
    cents = dollars_to_cents(body.amount)
    if cents <= 0:
        raise HTTPException(422, "Amount must be at least $0.01")
    source_id = body.source_account_id
    destination_id = body.destination_account_id
    reference = (body.reference or make_reference()).upper()
    with _db_lock, db_session() as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
            ids = [account_id for account_id in (source_id, destination_id) if account_id]
            found = {
                row["id"]: row
                for row in connection.execute(
                    f"SELECT * FROM accounts WHERE id IN ({','.join('?' for _ in ids)})", ids
                ).fetchall()
            }
            for account_id in ids:
                if account_id not in found:
                    raise HTTPException(404, "Account not found")
                if found[account_id]["status"] != "active":
                    raise HTTPException(409, "That account is not active")
            if source_id and body.transaction_type in ("withdrawal", "transfer"):
                if found[source_id]["balance_cents"] < cents:
                    raise HTTPException(409, "Insufficient funds for this transaction")
                connection.execute("UPDATE accounts SET balance_cents = balance_cents - ? WHERE id = ?", (cents, source_id))
            if destination_id:
                connection.execute("UPDATE accounts SET balance_cents = balance_cents + ? WHERE id = ?", (cents, destination_id))
            row = record_transaction(connection, body.transaction_type, source_id, destination_id, cents, reference, body.memo)
            connection.commit()
        except HTTPException:
            connection.rollback()
            raise
        except sqlite3.IntegrityError as error:
            connection.rollback()
            if "reference" in str(error).lower():
                raise HTTPException(409, "That transaction reference has already been used") from error
            raise HTTPException(409, "The transaction could not be completed") from error
        except Exception:
            connection.rollback()
            raise
    return transaction_dict(row)


@app.get("/api/alerts")
def alerts() -> dict:
    with db_session() as connection:
        rows = connection.execute(
            """SELECT t.*, COALESCE(c.full_name, 'External') AS customer_name,
               COALESCE(src.account_number, dst.account_number, '—') AS account_number
               FROM transactions t LEFT JOIN accounts src ON src.id=t.source_account_id
               LEFT JOIN accounts dst ON dst.id=t.destination_account_id
               LEFT JOIN customers c ON c.id=COALESCE(src.customer_id, dst.customer_id)
               WHERE t.risk_status='flagged' ORDER BY t.created_at DESC"""
        ).fetchall()
    return {"items": [transaction_dict(row) | {"customer_name": row["customer_name"], "account_number": row["account_number"]} for row in rows]}


@app.post("/api/transactions/{transaction_id}/review")
def review_transaction(transaction_id: int) -> dict:
    with db_session() as connection:
        cursor = connection.execute(
            "UPDATE transactions SET risk_status='reviewed' WHERE id=? AND risk_status='flagged'", (transaction_id,)
        )
        if cursor.rowcount == 0:
            raise HTTPException(404, "Open alert not found")
    return {"status": "reviewed", "transaction_id": transaction_id}


@app.get("/api/reports")
def reports(period: Literal["daily", "monthly", "yearly"] = "monthly") -> dict:
    cutoff = now_utc() - timedelta(days={"daily": 35, "monthly": 390, "yearly": 1825}[period])
    with db_session() as connection:
        rows = connection.execute(
            "SELECT transaction_type, amount_cents, created_at FROM transactions WHERE created_at >= ? ORDER BY created_at",
            (timestamp(cutoff),),
        ).fetchall()
    frame = pd.DataFrame([dict(row) for row in rows])
    if frame.empty:
        frame = pd.DataFrame(columns=["transaction_type", "amount_cents", "created_at", "date"])
    else:
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
        if period == "daily":
            frame["date"] = frame["created_at"].dt.strftime("%Y-%m-%d")
        elif period == "monthly":
            frame["date"] = frame["created_at"].dt.strftime("%Y-%m")
        else:
            frame["date"] = frame["created_at"].dt.strftime("%Y")
    rows_out = []
    for label, group in frame.groupby("date", sort=True):
        deposits = group.loc[group["transaction_type"] == "deposit", "amount_cents"].to_numpy(dtype=np.int64)
        withdrawals = group.loc[group["transaction_type"] == "withdrawal", "amount_cents"].to_numpy(dtype=np.int64)
        transfers = group.loc[group["transaction_type"] == "transfer", "amount_cents"].to_numpy(dtype=np.int64)
        rows_out.append({
            "date": str(label),
            "deposit_volume": money(int(np.sum(deposits))),
            "withdrawal_volume": money(int(np.sum(withdrawals))),
            "transfer_volume": money(int(np.sum(transfers))),
            "transaction_count": int(group.shape[0]),
        })
    sums = {kind: int(frame.loc[frame["transaction_type"] == kind, "amount_cents"].sum()) if not frame.empty else 0
            for kind in ("deposit", "withdrawal", "transfer")}
    total = sum(sums.values())
    return {
        "period": period,
        "transaction_count": int(len(frame)),
        "deposit_volume": money(sums["deposit"]),
        "withdrawal_volume": money(sums["withdrawal"]),
        "transfer_volume": money(sums["transfer"]),
        "average_transaction": money(int(np.mean(frame["amount_cents"].to_numpy(dtype=np.int64)))) if not frame.empty else 0,
        "largest_transaction": money(int(np.max(frame["amount_cents"].to_numpy(dtype=np.int64)))) if not frame.empty else 0,
        "records": rows_out,
        "source": "Meridian demo ledger",
        "currency": "USD",
    }


@app.get("/api/statements/{account_id}")
def statement(account_id: int, format: Literal["csv", "json"] = "csv"):
    with db_session() as connection:
        account = connection.execute(
            "SELECT a.*, c.full_name FROM accounts a JOIN customers c ON c.id=a.customer_id WHERE a.id=?", (account_id,)
        ).fetchone()
        if not account:
            raise HTTPException(404, "Account not found")
        rows = connection.execute(
            """SELECT * FROM transactions WHERE source_account_id=? OR destination_account_id=?
               ORDER BY created_at, id""",
            (account_id, account_id),
        ).fetchall()
    net_change = sum(
        row["amount_cents"] if row["destination_account_id"] == account_id else -row["amount_cents"]
        for row in rows
    )
    balance = account["balance_cents"] - net_change
    statement_rows = []
    for row in rows:
        direction = "Credit" if row["destination_account_id"] == account_id else "Debit"
        amount = money(row["amount_cents"])
        balance += row["amount_cents"] if direction == "Credit" else -row["amount_cents"]
        statement_rows.append({
            "date": row["created_at"],
            "reference": row["reference"],
            "type": row["transaction_type"].title(),
            "direction": direction,
            "description": row["memo"],
            "amount": amount,
            "running_balance": money(balance),
        })
    if format == "json":
        return {"account_number": account["account_number"], "customer_name": account["full_name"], "items": statement_rows}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["date", "reference", "type", "direction", "description", "amount", "running_balance"])
    writer.writeheader()
    writer.writerows(statement_rows)
    filename = f"statement-{account['account_number']}.csv"
    return StreamingResponse(iter([buffer.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/public-rates")
async def public_rates() -> dict:
    global _rates_cache, _rates_cached_at
    async with _rates_lock:
        if _rates_cache and _rates_cached_at and now_utc() - _rates_cached_at < timedelta(minutes=30):
            return _rates_cache
        try:
            async with httpx.AsyncClient(timeout=8, follow_redirects=True) as client:
                response = await client.get(FRED_CSV_URL, headers={"User-Agent": "MeridianBankingDemo/1.0"})
                response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text), na_values=[".", "", "NA"])
            frame = frame.dropna(subset=["DGS10", "DGS2"]).sort_values("observation_date")
            if frame.empty:
                raise ValueError("No recent yield data was published")
            row = frame.iloc[-1]
            _rates_cache = {
                "available": True,
                "as_of": str(row["observation_date"]),
                "ten_year": float(row["DGS10"]),
                "two_year": float(row["DGS2"]),
                "source": "Federal Reserve Bank of St. Louis · FRED",
                "source_url": "https://fred.stlouisfed.org/series/DGS10",
                "two_year_source_url": "https://fred.stlouisfed.org/series/DGS2",
            }
            _rates_cached_at = now_utc()
            return _rates_cache
        except (httpx.HTTPError, ValueError, KeyError, pd.errors.ParserError) as error:
            if _rates_cache:
                return _rates_cache | {"stale": True}
            return {
                "available": False,
                "as_of": None,
                "ten_year": None,
                "two_year": None,
                "source": "Federal Reserve Bank of St. Louis · FRED",
                "source_url": "https://fred.stlouisfed.org/series/DGS10",
                "message": "Public market data is temporarily unavailable.",
            }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

