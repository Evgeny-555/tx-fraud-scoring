from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from tx_fraud.config import load_config


def run_audit(raw_dir: Path, tx_file: str, id_file: str) -> dict:
    tx_path = (raw_dir / tx_file).as_posix()
    id_path = (raw_dir / id_file).as_posix()

    con = duckdb.connect(database=":memory:")
    con.execute(f"CREATE VIEW tx AS SELECT * FROM read_csv_auto('{tx_path}', sample_size=20000)")
    con.execute(f"CREATE VIEW idn AS SELECT * FROM read_csv_auto('{id_path}', sample_size=20000)")

    summary = con.execute(
        """
        SELECT
            COUNT(*) AS tx_rows,
            COUNT(DISTINCT TransactionID) AS tx_unique_ids,
            SUM(isFraud) AS fraud_count,
            AVG(isFraud) AS fraud_rate,
            MIN(TransactionDT) AS dt_min,
            MAX(TransactionDT) AS dt_max,
            (MAX(TransactionDT) - MIN(TransactionDT)) / 86400.0 AS span_days,
            COUNT(DISTINCT card1) AS unique_card1,
            COUNT(
                DISTINCT card1 || '_' || COALESCE(CAST(addr1 AS VARCHAR), 'NA')
            ) AS unique_card_addr
        FROM tx
        """
    ).fetchone()

    id_summary = con.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM idn) AS id_rows,
            COUNT(i.TransactionID) AS matched_rows,
            AVG(CASE WHEN i.TransactionID IS NOT NULL THEN 1.0 ELSE 0.0 END) AS id_coverage,
            AVG(CASE WHEN i.TransactionID IS NOT NULL THEN t.isFraud END) AS fraud_rate_with_id,
            AVG(CASE WHEN i.TransactionID IS NULL THEN t.isFraud END) AS fraud_rate_without_id
        FROM tx t
        LEFT JOIN idn i ON t.TransactionID = i.TransactionID
        """
    ).fetchone()

    amt_stats = con.execute(
        """
        SELECT
            MIN(TransactionAmt) AS amt_min,
            QUANTILE_CONT(TransactionAmt, 0.50) AS amt_p50,
            QUANTILE_CONT(TransactionAmt, 0.95) AS amt_p95,
            QUANTILE_CONT(TransactionAmt, 0.99) AS amt_p99,
            MAX(TransactionAmt) AS amt_max,
            AVG(TransactionAmt) AS amt_mean,
            STDDEV_SAMP(TransactionAmt) AS amt_std,
            AVG(
                CASE WHEN ROUND(TransactionAmt, 2) <> TransactionAmt THEN 1.0 ELSE 0.0 END
            ) AS subcent_frac,
            AVG(
                CASE WHEN ROUND(TransactionAmt, 2) <> TransactionAmt THEN isFraud END
            ) AS fraud_rate_subcent,
            AVG(
                CASE WHEN ROUND(TransactionAmt, 2) = TransactionAmt THEN isFraud END
            ) AS fraud_rate_twodec
        FROM tx
        """
    ).fetchone()

    dups = con.execute(
        """
        SELECT
            (SELECT SUM(cnt - 1) FROM (
                SELECT COUNT(*) AS cnt
                FROM tx
                GROUP BY TransactionDT, card1, TransactionAmt, ProductCD
                HAVING COUNT(*) > 1
            )) AS exact_dt_card_amt_prod_dups,
            (SELECT SUM(cnt - 1) FROM (
                SELECT COUNT(*) AS cnt
                FROM tx
                GROUP BY TransactionDT, card1
                HAVING COUNT(*) > 1
            )) AS same_dt_card1_bursts
        """
    ).fetchone()

    missing_rates = con.execute(
        """
        SELECT
            AVG(CASE WHEN card2 IS NULL THEN 1.0 ELSE 0.0 END) AS null_card2,
            AVG(CASE WHEN addr1 IS NULL THEN 1.0 ELSE 0.0 END) AS null_addr1,
            AVG(CASE WHEN dist1 IS NULL THEN 1.0 ELSE 0.0 END) AS null_dist1,
            AVG(CASE WHEN dist2 IS NULL THEN 1.0 ELSE 0.0 END) AS null_dist2,
            AVG(CASE WHEN P_emaildomain IS NULL THEN 1.0 ELSE 0.0 END) AS null_p_email,
            AVG(CASE WHEN R_emaildomain IS NULL THEN 1.0 ELSE 0.0 END) AS null_r_email,
            AVG(CASE WHEN D1 IS NULL THEN 1.0 ELSE 0.0 END) AS null_d1,
            AVG(CASE WHEN D15 IS NULL THEN 1.0 ELSE 0.0 END) AS null_d15,
            AVG(CASE WHEN M4 IS NULL THEN 1.0 ELSE 0.0 END) AS null_m4
        FROM tx
        """
    ).fetchone()

    # Check 30-day (2,592,000s) time windows
    windows = con.execute(
        """
        SELECT
            FLOOR((TransactionDT - (SELECT MIN(TransactionDT) FROM tx)) / 2592000) AS month_idx,
            COUNT(*) AS n_tx,
            SUM(isFraud) AS n_fraud,
            AVG(isFraud) AS fraud_rate,
            AVG(CASE WHEN dist1 IS NULL THEN 1.0 ELSE 0.0 END) AS null_dist1_rate,
            AVG(CASE WHEN id.TransactionID IS NOT NULL THEN 1.0 ELSE 0.0 END) AS id_match_rate,
            AVG(t.TransactionAmt) AS avg_amt
        FROM tx t
        LEFT JOIN idn id ON t.TransactionID = id.TransactionID
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    # Check product code breakdown
    products = con.execute(
        """
        SELECT
            ProductCD,
            COUNT(*) AS n_tx,
            AVG(isFraud) AS fraud_rate,
            AVG(CASE WHEN id.TransactionID IS NOT NULL THEN 1.0 ELSE 0.0 END) AS id_match_rate
        FROM tx t
        LEFT JOIN idn id ON t.TransactionID = id.TransactionID
        GROUP BY 1
        ORDER BY n_tx DESC
        """
    ).fetchall()

    result = {
        "summary": {
            "tx_rows": int(summary[0]),
            "tx_unique_ids": int(summary[1]),
            "fraud_count": int(summary[2]),
            "fraud_rate": float(summary[3]),
            "dt_min": int(summary[4]),
            "dt_max": int(summary[5]),
            "span_days": round(float(summary[6]), 2),
            "unique_card1": int(summary[7]),
            "unique_card_addr": int(summary[8]),
        },
        "identity_join": {
            "id_rows": int(id_summary[0]),
            "matched_rows": int(id_summary[1]),
            "id_coverage": round(float(id_summary[2]), 4),
            "fraud_rate_with_id": round(float(id_summary[3]), 4),
            "fraud_rate_without_id": round(float(id_summary[4]), 4),
        },
        "amount": {
            "min": round(float(amt_stats[0]), 3),
            "p50": round(float(amt_stats[1]), 2),
            "p95": round(float(amt_stats[2]), 2),
            "p99": round(float(amt_stats[3]), 2),
            "max": round(float(amt_stats[4]), 2),
            "mean": round(float(amt_stats[5]), 2),
            "std": round(float(amt_stats[6]), 2),
            "subcent_frac": round(float(amt_stats[7]), 4),
            "fraud_rate_subcent": round(float(amt_stats[8]), 4),
            "fraud_rate_twodec": round(float(amt_stats[9]), 4),
        },
        "duplicates": {
            "exact_dt_card_amt_prod_dups": int(dups[0] or 0),
            "same_dt_card1_bursts": int(dups[1] or 0),
        },
        "missing_rates": {
            "card2": round(float(missing_rates[0]), 4),
            "addr1": round(float(missing_rates[1]), 4),
            "dist1": round(float(missing_rates[2]), 4),
            "dist2": round(float(missing_rates[3]), 4),
            "P_emaildomain": round(float(missing_rates[4]), 4),
            "R_emaildomain": round(float(missing_rates[5]), 4),
            "D1": round(float(missing_rates[6]), 4),
            "D15": round(float(missing_rates[7]), 4),
            "M4": round(float(missing_rates[8]), 4),
        },
        "monthly_windows": [
            {
                "window_30d_idx": int(row[0]),
                "n_tx": int(row[1]),
                "n_fraud": int(row[2]),
                "fraud_rate": round(float(row[3]), 4),
                "null_dist1_rate": round(float(row[4]), 4),
                "id_match_rate": round(float(row[5]), 4),
                "avg_amt": round(float(row[6]), 2),
            }
            for row in windows
        ],
        "product_breakdown": [
            {
                "ProductCD": str(row[0]),
                "n_tx": int(row[1]),
                "fraud_rate": round(float(row[2]), 4),
                "id_match_rate": round(float(row[3]), 4),
            }
            for row in products
        ],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit IEEE-CIS raw dataset")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out-json", default="reports/data_audit.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    audit = run_audit(cfg.raw_dir, cfg.transaction_file, cfg.identity_file)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
