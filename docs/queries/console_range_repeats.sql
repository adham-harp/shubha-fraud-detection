-- How often do accounts repeat in the console range (steps 1 to 240)?
-- Read-only. Run it on the console database built from the Shubha-Sim console_range.csv, for example:
--   sqlite3 -readonly data/console.db < docs/queries/console_range_repeats.sql
-- It reads only the tables transactions and transaction_types (never the label table). Tests do not run this file
-- against real data; tests/test_console_casefile.py only checks that it parses and runs on a tiny invented database.

-- 1. TRANSFER and CASH_OUT rows in steps 1 to 240
SELECT COUNT(*) AS transfer_and_cash_out_rows
FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id
WHERE tt.type_name IN ('TRANSFER', 'CASH_OUT') AND t.step BETWEEN 1 AND 240;

-- 2. distinct receivers among those rows
SELECT COUNT(DISTINCT t.receiver_id) AS distinct_receivers
FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id
WHERE tt.type_name IN ('TRANSFER', 'CASH_OUT') AND t.step BETWEEN 1 AND 240;

-- 3. receivers that receive more than once among those rows
SELECT COUNT(*) AS receivers_more_than_once FROM (
  SELECT t.receiver_id
  FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id
  WHERE tt.type_name IN ('TRANSFER', 'CASH_OUT') AND t.step BETWEEN 1 AND 240
  GROUP BY t.receiver_id HAVING COUNT(*) > 1);

-- 4. distinct senders among those rows (compare with the row count of query 1)
SELECT COUNT(DISTINCT t.sender_id) AS distinct_senders
FROM transactions t JOIN transaction_types tt ON tt.type_id = t.type_id
WHERE tt.type_name IN ('TRANSFER', 'CASH_OUT') AND t.step BETWEEN 1 AND 240;

-- 5. senders that send more than once, over all transaction types in steps 1 to 240
SELECT COUNT(*) AS senders_more_than_once FROM (
  SELECT sender_id FROM transactions WHERE step BETWEEN 1 AND 240
  GROUP BY sender_id HAVING COUNT(*) > 1);
