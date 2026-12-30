"""mock_zap.py - Local Flask webhook mock appending received JSON to sheet_rows.csv."""
import csv
import os
from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHEET_ROWS_CSV = os.path.join(BASE_DIR, "sheet_rows.csv")

app = Flask(__name__)


@app.route("/hooks/catch/expense", methods=["POST"])
def catch_expense():
    data = request.get_json(force=True)
    row = {
        "shop": data.get("shop", "Unknown"),
        "total_inr": data.get("total_inr", 0),
        "category": data.get("category", "misc"),
        "source": data.get("source", "text"),
    }
    exists = os.path.exists(SHEET_ROWS_CSV) and os.path.getsize(SHEET_ROWS_CSV) > 0
    with open(SHEET_ROWS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["shop", "total_inr", "category", "source"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return jsonify({"status": "saved", "row": row}), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055, debug=False)
