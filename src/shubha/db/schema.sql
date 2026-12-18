-- Fraud Detection Database (SQLite, 3NF)
-- Tables: transaction_types, accounts, transactions, fraud_labels, predictions_log
-- Run with: sqlite3 shubha.db < schema.sql   (or executescript from Python)

PRAGMA foreign_keys = ON;

-- 1) transaction_types: the type name is stored once instead of millions of times
CREATE TABLE transaction_types (
  type_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  type_name TEXT NOT NULL UNIQUE            -- Shubha-Sim: PAYMENT, TRANSFER, CASH_OUT, CASH_IN, BILL_PAY, AIRTIME
);

-- 2) accounts: each account is stored once (as sender or receiver)
CREATE TABLE accounts (
  account_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  account_name TEXT NOT NULL UNIQUE         -- e.g. C123..., M123...
);

-- 3) transactions: the facts of each transaction
CREATE TABLE transactions (
  transaction_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  step             INTEGER NOT NULL,        -- 1 step = 1 hour
  type_id          INTEGER NOT NULL,
  amount           REAL    NOT NULL,
  sender_id        INTEGER NOT NULL,
  receiver_id      INTEGER NOT NULL,
  old_balance_orig REAL    NOT NULL,
  new_balance_orig REAL    NOT NULL,
  old_balance_dest REAL    NOT NULL,
  new_balance_dest REAL    NOT NULL,
  -- Shubha-Sim causal features (docs/sim_spec.md). Added without removing any column; they stay NULL for a
  -- row loaded from a file that has none of them. The balances above are kept for display only.
  sender_account_age_days    INTEGER NULL CHECK (sender_account_age_days IS NULL OR sender_account_age_days >= 0),
  recipient_account_age_days INTEGER NULL CHECK (recipient_account_age_days IS NULL OR recipient_account_age_days >= 0),
  new_device         INTEGER NULL CHECK (new_device IS NULL OR new_device IN (0, 1)),
  location_change    TEXT    NULL CHECK (location_change IS NULL OR location_change IN ('same_city', 'other_city', 'foreign')),
  tx_count_1h        INTEGER NULL CHECK (tx_count_1h IS NULL OR tx_count_1h >= 0),
  amount_vs_avg      REAL    NULL CHECK (amount_vs_avg IS NULL OR amount_vs_avg >= 0),
  new_recipient      INTEGER NULL CHECK (new_recipient IS NULL OR new_recipient IN (0, 1)),
  recipient_reports  INTEGER NULL CHECK (recipient_reports IS NULL OR recipient_reports >= 0),
  failed_logins_24h  INTEGER NULL CHECK (failed_logins_24h IS NULL OR failed_logins_24h >= 0),
  channel            TEXT    NULL CHECK (channel IS NULL OR channel IN ('app', 'ussd', 'agent')),
  kyc_level          TEXT    NULL CHECK (kyc_level IS NULL OR kyc_level IN ('basic', 'verified')),
  CONSTRAINT fk_tx_type     FOREIGN KEY (type_id)     REFERENCES transaction_types (type_id),
  CONSTRAINT fk_tx_sender   FOREIGN KEY (sender_id)   REFERENCES accounts (account_id),
  CONSTRAINT fk_tx_receiver FOREIGN KEY (receiver_id) REFERENCES accounts (account_id)
);
CREATE INDEX idx_tx_type     ON transactions (type_id);
CREATE INDEX idx_tx_sender   ON transactions (sender_id);
CREATE INDEX idx_tx_receiver ON transactions (receiver_id);
CREATE INDEX idx_tx_step     ON transactions (step);

-- 4) fraud_labels: labels kept apart from the transaction facts (1-to-1)
CREATE TABLE fraud_labels (
  transaction_id   INTEGER PRIMARY KEY,
  is_fraud         INTEGER NOT NULL DEFAULT 0 CHECK (is_fraud IN (0, 1)),
  is_flagged_fraud INTEGER NOT NULL DEFAULT 0 CHECK (is_flagged_fraud IN (0, 1)),
  CONSTRAINT fk_label_tx FOREIGN KEY (transaction_id)
    REFERENCES transactions (transaction_id) ON DELETE CASCADE
);
CREATE INDEX idx_fraud ON fraud_labels (is_fraud);

-- 5) predictions_log: written by the web app; the analyst decision is the future training data
CREATE TABLE predictions_log (
  prediction_id     INTEGER PRIMARY KEY AUTOINCREMENT,
  transaction_id    INTEGER NULL,           -- NULL = transaction typed by the user
  created_at        TEXT    NOT NULL DEFAULT CURRENT_TIMESTAMP,
  model_name        TEXT    NOT NULL,
  model_version     TEXT    NOT NULL,       -- e.g. nb-v1
  fraud_probability REAL    NOT NULL CHECK (fraud_probability BETWEEN 0 AND 1),
  verdict           TEXT    NOT NULL,       -- FRAUD / NOT_FRAUD
  reasons           TEXT    NULL,
  analyst_decision  TEXT    NULL CHECK (analyst_decision IN ('fraud', 'legitimate')),
  reviewed_at       TEXT    NULL,
  CONSTRAINT fk_pred_tx FOREIGN KEY (transaction_id)
    REFERENCES transactions (transaction_id) ON DELETE SET NULL
);
CREATE INDEX idx_pred_tx      ON predictions_log (transaction_id);
CREATE INDEX idx_pred_created ON predictions_log (created_at);
