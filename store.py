"""Synthetic store data, read tools, deterministic policy and the write actions.

Everything in this module is code-controlled. The customer id always comes from
the caller's session, never from model output.
"""
from supervisor import RETURN_WINDOW_DAYS, return_eligible

APPROVAL_PRICE = 200.0

# Handwritten synthetic fixtures: no real customers, orders or products.
ORDERS = [
    # order_id, customer, sku, price, age_days, final_sale
    ("A100", "C1", "RED", 59.0, 12, 0),
    ("A200", "C1", "BLUE", 59.0, 45, 0),
    ("A300", "C1", "BLUE", 39.0, 3, 1),
    ("A400", "C1", "PRO-BLACK", 329.0, 5, 0),
    ("B100", "C2", "BLUE", 59.0, 4, 0),
    ("C100", "C1", "JKT-M", 120.0, 8, 0),
]
INVENTORY = [
    # sku, product, description, quantity
    ("BLUE", "headphones", "blue headphones", 4),
    ("RED", "headphones", "red headphones", 0),
    ("BLACK", "headphones", "black headphones", 7),
    ("PRO-BLACK", "pro-headphones", "black pro headphones", 2),
    ("PRO-SILVER", "pro-headphones", "silver pro headphones", 3),
    ("JKT-M", "jacket", "jacket, size medium", 0),
    ("JKT-L", "jacket", "jacket, size large", 3),
]
# A SKU is only accepted from the planner if the request actually names it.
SKU_WORDS = {"BLUE": ("blue",), "RED": ("red",), "BLACK": ("black",),
             "PRO-BLACK": ("black",), "PRO-SILVER": ("silver",),
             "JKT-M": ("medium", "jkt-m"), "JKT-L": ("large", "jkt-l")}


class ToolError(Exception):
    """Permanent tool failure (bad input, not found, not allowed)."""


class TransientToolError(Exception):
    """Failure that is worth retrying."""


def init_store(db):
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS orders(order_id TEXT PRIMARY KEY, customer TEXT,"
                   " sku TEXT, price REAL, age_days INTEGER, final_sale INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS inventory(sku TEXT PRIMARY KEY, product TEXT,"
                   " description TEXT, quantity INTEGER CHECK(quantity >= 0))")
        db.execute("CREATE TABLE IF NOT EXISTS rmas(order_id TEXT PRIMARY KEY, task_id TEXT UNIQUE)")
        db.execute("CREATE TABLE IF NOT EXISTS reservations(task_id TEXT PRIMARY KEY, sku TEXT)")
        db.executemany("INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?)", ORDERS)
        db.executemany("INSERT OR IGNORE INTO inventory VALUES(?,?,?,?)", INVENTORY)


def get_order(db, customer, order_id):
    row = db.execute("SELECT order_id,customer,sku,price,age_days,final_sale FROM orders"
                     " WHERE order_id=?", (order_id.upper(),)).fetchone()
    if row is None:
        raise ToolError("order_not_found")
    if row[1] != customer:
        raise ToolError("not_authorized")
    record = {"order_id": row[0], "sku": row[2], "price": row[3],
              "age_days": row[4], "final_sale": bool(row[5])}
    record["product"] = db.execute("SELECT product FROM inventory WHERE sku=?",
                                   (row[2],)).fetchone()[0]
    return record


def get_return_policy():
    return {"window_days": RETURN_WINDOW_DAYS, "final_sale_returnable": False}


def check_stock(db, sku):
    row = db.execute("SELECT sku,product,quantity FROM inventory WHERE sku=?",
                     (sku.upper(),)).fetchone()
    if row is None:
        raise ToolError("sku_not_found")
    return {"sku": row[0], "product": row[1], "quantity": row[2], "available": row[2] > 0}


def list_variants(db, product_or_sku):
    key = product_or_sku.strip()
    rows = db.execute(
        "SELECT sku,quantity FROM inventory WHERE product=COALESCE("
        "(SELECT product FROM inventory WHERE sku=?), ?) ORDER BY sku",
        (key.upper(), key.lower())).fetchall()
    if not rows:
        raise ToolError("product_not_found")
    return {"variants": [{"sku": sku, "quantity": qty} for sku, qty in rows]}


def decide_return(record):
    """The only source of truth for return eligibility."""
    if record["final_sale"]:
        return False, "final_sale"
    if not return_eligible(record):
        return False, "outside_window"
    return True, "within_window"


def commit_action(db, task_id, intent, order_id, sku):
    """Perform the approved write atomically. Idempotent per task id."""
    with db:
        mine = db.execute("SELECT order_id FROM rmas WHERE task_id=?", (task_id,)).fetchone()
        if mine is None:
            if db.execute("SELECT 1 FROM rmas WHERE order_id=?", (order_id,)).fetchone():
                raise ToolError("return_already_open")
            db.execute("INSERT INTO rmas(order_id,task_id) VALUES(?,?)", (order_id, task_id))
        action = {"rma": "RMA-" + order_id}
        if intent == "exchange":
            if db.execute("SELECT 1 FROM reservations WHERE task_id=?", (task_id,)).fetchone() is None:
                changed = db.execute("UPDATE inventory SET quantity=quantity-1"
                                     " WHERE sku=? AND quantity>0", (sku,)).rowcount
                if not changed:
                    raise ToolError("exchange_out_of_stock")  # rolls the RMA back too
                db.execute("INSERT INTO reservations VALUES(?,?)", (task_id, sku))
            action["reserved_sku"] = sku
    return action
