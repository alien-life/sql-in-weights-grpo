"""Deterministic NovaMart e-commerce SQLite database for parametric SQL-in-weights."""

from __future__ import annotations

import sqlite3
from typing import Any

SCHEMA_SQL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    tier TEXT NOT NULL
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price INTEGER NOT NULL,
    stock INTEGER NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    status TEXT NOT NULL,
    order_date TEXT NOT NULL
);

CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    qty INTEGER NOT NULL
);
""".strip()

CUSTOMERS: tuple[tuple[int, str, str, str], ...] = (
    (1, "Maya Lin", "Austin", "gold"),
    (2, "Noah Patel", "Seattle", "silver"),
    (3, "Clara Diaz", "Boston", "gold"),
    (4, "Liam Brooks", "Denver", "bronze"),
    (5, "Aisha Khan", "Austin", "silver"),
    (6, "Owen Park", "Seattle", "gold"),
    (7, "Elena Rossi", "Boston", "bronze"),
    (8, "Mateo Silva", "Denver", "silver"),
    (9, "Priya Nair", "Austin", "gold"),
    (10, "Lucas Meyer", "Seattle", "bronze"),
    (11, "Zoe Chen", "Boston", "silver"),
    (12, "Hugo Martin", "Denver", "bronze"),  # intentionally has 0 orders
)

PRODUCTS: tuple[tuple[int, str, str, int, int], ...] = (
    (1, "USB-C Hub", "electronics", 45, 30),
    (2, "Mechanical Keyboard", "electronics", 120, 15),
    (3, "Wireless Mouse", "electronics", 35, 40),
    (4, "Desk Lamp", "home", 50, 22),
    (5, "French Press", "home", 30, 18),
    (6, "Wool Throw", "home", 85, 10),
    (7, "Rain Jacket", "apparel", 110, 12),
    (8, "Merino Beanie", "apparel", 25, 35),
    (9, "Canvas Tote", "apparel", 20, 50),
    (10, "SQL Internals", "books", 40, 25),
    (11, "Python Tricks", "books", 35, 20),
    (12, "Ceramic Planter", "home", 28, 14),  # intentionally never ordered
)

ORDERS: tuple[tuple[int, int, str, str], ...] = (
    (101, 1, "paid", "2026-01-05"),
    (102, 1, "shipped", "2026-02-12"),
    (103, 2, "shipped", "2026-01-10"),
    (104, 3, "paid", "2026-01-18"),
    (105, 3, "cancelled", "2026-02-02"),
    (106, 4, "pending", "2026-02-14"),
    (107, 5, "shipped", "2026-01-22"),
    (108, 6, "paid", "2026-01-25"),
    (109, 6, "shipped", "2026-02-19"),
    (110, 6, "paid", "2026-03-01"),
    (111, 7, "cancelled", "2026-02-05"),
    (112, 8, "shipped", "2026-02-09"),
    (113, 9, "paid", "2026-02-21"),
    (114, 9, "shipped", "2026-03-04"),
    (115, 10, "pending", "2026-03-06"),
    (116, 11, "paid", "2026-03-08"),
    (117, 2, "cancelled", "2026-03-09"),
    (118, 5, "paid", "2026-03-11"),
)

ORDER_ITEMS: tuple[tuple[int, int, int, int], ...] = (
    (1, 101, 2, 1),
    (2, 101, 3, 2),
    (3, 102, 10, 1),
    (4, 103, 1, 2),
    (5, 103, 8, 1),
    (6, 104, 7, 1),
    (7, 104, 9, 3),
    (8, 105, 4, 1),
    (9, 106, 11, 2),
    (10, 107, 5, 1),
    (11, 107, 9, 2),
    (12, 108, 2, 1),
    (13, 108, 10, 2),
    (14, 109, 6, 1),
    (15, 110, 1, 1),
    (16, 110, 3, 1),
    (17, 111, 8, 2),
    (18, 112, 4, 2),
    (19, 112, 5, 1),
    (20, 113, 7, 1),
    (21, 113, 11, 1),
    (22, 114, 6, 2),
    (23, 115, 3, 1),
    (24, 116, 10, 1),
    (25, 117, 1, 1),
    (26, 118, 4, 1),
)

TABLE_DATA: dict[str, tuple[tuple[str, ...], tuple[tuple[Any, ...], ...]]] = {
    "customers": (("customer_id", "name", "city", "tier"), CUSTOMERS),
    "products": (("product_id", "name", "category", "price", "stock"), PRODUCTS),
    "orders": (("order_id", "customer_id", "status", "order_date"), ORDERS),
    "order_items": (("item_id", "order_id", "product_id", "qty"), ORDER_ITEMS),
}


def build_connection() -> sqlite3.Connection:
    """Create a fresh, deterministic, read-only in-memory NovaMart SQLite DB."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(SCHEMA_SQL)
    conn.executemany(
        "INSERT INTO customers(customer_id, name, city, tier) VALUES (?, ?, ?, ?)",
        CUSTOMERS,
    )
    conn.executemany(
        "INSERT INTO products(product_id, name, category, price, stock) VALUES (?, ?, ?, ?, ?)",
        PRODUCTS,
    )
    conn.executemany(
        "INSERT INTO orders(order_id, customer_id, status, order_date) VALUES (?, ?, ?, ?)",
        ORDERS,
    )
    conn.executemany(
        "INSERT INTO order_items(item_id, order_id, product_id, qty) VALUES (?, ?, ?, ?)",
        ORDER_ITEMS,
    )
    conn.commit()
    conn.execute("PRAGMA query_only = ON;")
    return conn


def run_query(
    sql: str,
    conn: sqlite3.Connection | None = None,
) -> tuple[list[str], list[list[Any]]]:
    """Execute a read-only SELECT/WITH query and return (columns, canonical_rows)."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Empty SQL query")
    if ";" in cleaned:
        raise ValueError("Only a single SQL statement is allowed")
    first_kw = cleaned.split(None, 1)[0].upper()
    if first_kw not in {"SELECT", "WITH"}:
        raise ValueError(
            f"Only read-only SELECT/WITH queries are allowed, got {first_kw!r}"
        )

    own_conn = conn is None
    active_conn = build_connection() if own_conn else conn
    try:
        cur = active_conn.execute(cleaned)
        columns = [desc[0] for desc in (cur.description or [])]
        raw_rows = cur.fetchall()
        rows: list[list[Any]] = []
        for row in raw_rows:
            out_row: list[Any] = []
            for val in row:
                if isinstance(val, float):
                    out_row.append(round(val, 2))
                else:
                    out_row.append(val)
            rows.append(out_row)
        return columns, rows
    finally:
        if own_conn:
            active_conn.close()


def schema_text() -> str:
    """Return compact DDL schema text for inclusion in the system prompt."""
    return SCHEMA_SQL


def database_dump() -> dict[str, dict[str, Any]]:
    """Return full table contents for inspection / UI DB explorer."""
    return {
        name: {
            "columns": list(cols),
            "rows": [list(r) for r in rows],
        }
        for name, (cols, rows) in TABLE_DATA.items()
    }
