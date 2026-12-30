"""dispute_tools.py - UPI dispute lookup tools over upi_txns.csv."""
import csv
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TXNS_CSV = os.path.join(BASE_DIR, "upi_txns.csv")


def _load_txns():
    with open(TXNS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_last_failed(payer_id):
    txns = [r for r in _load_txns() if r["payer_id"] == payer_id and r["status"] == "FAILED"]
    if not txns:
        return {"found": False, "payer_id": payer_id, "error": "No failed transaction found"}
    last = txns[-1]
    return {"found": True, "payer_id": payer_id, "txn_id": last["txn_id"], "payee_id": last["payee_id"], "amount_inr": float(last["amount_inr"])}


def get_refund_status(txn_id):
    for r in _load_txns():
        if r["txn_id"] == txn_id:
            return {"found": True, "txn_id": txn_id, "status": r["status"], "refund_status": r["refund_status"]}
    return {"found": False, "txn_id": txn_id, "error": "Transaction not found"}


def calc_refund_amount(txn_id):
    for r in _load_txns():
        if r["txn_id"] == txn_id:
            amt = float(r["amount_inr"])
            eligible = r["status"] == "FAILED"
            return {"found": True, "txn_id": txn_id, "original_amount_inr": amt, "refund_amount_inr": round(amt, 2) if eligible else 0.0, "eligible": eligible}
    return {"found": False, "txn_id": txn_id, "error": "Transaction not found"}


if __name__ == "__main__":
    for pid in ["P0001", "P0002", "P0003", "P0005", "P0007"]:
        f_res = find_last_failed(pid)
        assert f_res["found"] is True
        s_res = get_refund_status(f_res["txn_id"])
        assert s_res["status"] == "FAILED"
        a_res = calc_refund_amount(f_res["txn_id"])
        assert a_res["eligible"] is True and 10 <= a_res["refund_amount_inr"] <= 5000
    print("All 5 assert tests passed!")
