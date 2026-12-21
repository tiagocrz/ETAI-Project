"""
Local interface: `python main.py serve` serves the pages in interface/ and a small JSON API on this computer only
(127.0.0.1), with Python's standard library. Every prediction goes through the client's code (`fill_customer`,
`predict_purchases`), so the interface and `python main.py client` always agree; nothing is retrained.
"""
import io
import json
import traceback
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from src.cleaning import clean
from src.client import fill_customer, load_context, predict_purchases, read_purchase
from src.data import ROOT, load_raw
from src.explain import plain
from src.train import write_json

INTERFACE = ROOT / "interface"
MAX_BODY = 1_000_000       # bytes; one purchase is a few hundred


def purchase_details(row: pd.Series) -> dict:
    """
    What the interface shows next to a prediction: the purchase (date, amount), the customer's zone and
    salesperson, and their history as the row itself records it. `row` is the cleaned purchase. (Train ends in
    Feb 2025, before every test purchase, so a timeline from training rows would leave out the latest months.)
    """
    return {"date": row["purchase_date"].strftime("%Y-%m-%d"), "amount": plain(row["Total a Pagar"]),
            "zone": plain(row["commercial_zone"]), "salesperson": plain(row["salesperson"]),
            "earlier_purchases": plain(row["prior_purchase_count"]), "usual_gap_days": plain(row["prior_mean_gap_days"]),
            "days_since_previous": plain(row["days_since_previous_purchase"]), "spend_365d": plain(row["spend_365d"])}


def write_dashboard(cfg: dict):
    """
    Predicts every test.csv purchase on its own (the same rows as `python main.py predict`), with the reasons and
    the suggested action, and writes results_dir/dashboard.json for the Overview and Customers pages. Each
    customer is shown by their latest test purchase: picked for display after predicting, so no prediction uses
    another test row.
    """
    ctx = load_context(cfg)
    test = load_raw(cfg, "test_file")
    results = predict_purchases(test, ctx)
    rows = clean(test, cfg)
    latest = {}
    for i in rows[cfg["data"]["date_column"]].argsort(kind="stable"):    # later purchases overwrite earlier ones
        latest[results[i]["customer_id"]] = {**results[i], **purchase_details(rows.iloc[i])}
    write_json({"models": {task: ctx[task]["meta"]["trained_at"] for task in ("classification", "regression")},
                "customers": list(latest.values())}, ROOT / cfg["output"]["results_dir"] / "dashboard.json")
    print(f"Dashboard: {len(test)} test purchases predicted, {len(latest)} customers shown by their latest purchase")


def predict_request(body: dict, ctx: dict) -> dict:
    """
    One purchase sent by the interface: {"csv": "<text>"}, a one-row CSV with the columns of test.csv, or
    {"purchase": {column: value}}, from the form. Same path as `python main.py client`.
    """
    if "csv" in body:
        purchase = read_purchase(io.StringIO(body["csv"]), "The CSV file")
    else:
        purchase = pd.DataFrame([body.get("purchase") or {}])
    row, kind, notes = fill_customer(purchase, ctx)
    result = predict_purchases(row, ctx)[0]
    return {**result, **purchase_details(clean(row, ctx["cfg"]).iloc[0]), "kind": kind, "notes": notes}


def page_data(cfg: dict, ctx: dict) -> str:
    """
    data.js, the script the pages read on load: the dashboard, the global explanations, the decision threshold
    and the averages the explanations start from, and the customers and categories for the purchase form.
    """
    results = ROOT / cfg["output"]["results_dir"]
    missing = [name for name in ("explain.json", "dashboard.json") if not (results / name).exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not found in {results}: run `python main.py explain` first")
    summary = json.loads((results / "explain.json").read_text())
    dashboard = json.loads((results / "dashboard.json").read_text())
    for task in ("classification", "regression"):
        if dashboard["models"][task] != ctx[task]["meta"]["trained_at"]:
            raise RuntimeError(f"dashboard.json was made with an older {task} model: run `python main.py explain` again")
    id_col, date_col = cfg["data"]["group_column"], cfg["data"]["date_column"]
    latest = ctx["latest"].reset_index().sort_values(id_col)
    picker = {"customers": [{"id": plain(row[id_col]), "last": row[date_col].strftime("%Y-%m-%d"),
                             "purchases": plain(row["prior_purchase_count"] + 1)} for _, row in latest.iterrows()],
              "options": {col: sorted(ctx["train"][col].dropna().unique().tolist())
                          for col in ("payment_type", "transport_method", "salesperson")}}
    values = {"CUSTOMERS": dashboard["customers"], "GLOBAL": summary, "PICKER": picker,
              "TODAY": max(c["date"] for c in dashboard["customers"]),
              "RETURN_CUT": 100 * summary["threshold"],
              "AVERAGE_CHANCE": 100 * summary["models"]["classification"]["base_value"],
              "AVERAGE_SPEND": summary["models"]["regression"]["base_value"]}
    return "// Made by `python main.py serve` from results/explain.json and results/dashboard.json.\n" + "".join(
        f"const {name} = {json.dumps(value)};\n" for name, value in values.items())


class Handler(SimpleHTTPRequestHandler):
    """Static files from interface/, data.js, and POST /api/predict."""
    # Windows looks file types up in its registry, where other programs sometimes change .js to text/plain
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".html": "text/html", ".js": "text/javascript",
                      ".css": "text/css", ".ttf": "font/ttf"}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(INTERFACE), **kwargs)

    def send_body(self, body: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")         # the pages always show the latest results
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/data.js":
            self.send_body(self.server.data_js.encode(), "text/javascript; charset=utf-8")
        else:
            super().do_GET()

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.send_body(json.dumps({"error": "That file is too large for one purchase."}).encode(),
                           "application/json", 413)
            return
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            answer, status = predict_request(body, self.server.ctx), 200
        except (ValueError, KeyError, TypeError) as error:     # bad input: the person can fix it
            answer, status = {"error": str(error)}, 400
        except Exception:                                      # a bug: details in the terminal, not the page
            traceback.print_exc()
            answer, status = {"error": "Something went wrong; the terminal running the server shows the details."}, 500
        self.send_body(json.dumps(answer).encode(), "application/json", status)

    def log_message(self, format, *args):
        if self.path.startswith("/api/"):                      # requests for pages and fonts stay quiet
            super().log_message(format, *args)


def run_server(cfg: dict, open_browser: bool = True):
    """`python main.py serve`: loads the models once, then serves the interface until Ctrl+C."""
    host, port = cfg["interface"]["host"], cfg["interface"]["port"]
    try:
        server = ThreadingHTTPServer((host, port), Handler)    # before loading the models, so a busy port fails fast
    except OSError as error:
        raise SystemExit(f"Can't use port {port} ({error.strerror}): stop the program using it, or change "
                         f"interface.port in the config")
    ctx = load_context(cfg)
    server.ctx, server.data_js = ctx, page_data(cfg, ctx)
    url = f"http://{host}:{port}/"
    print(f"Interface running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        server.server_close()
