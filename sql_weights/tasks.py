"""Atomic-fact SFT generator and 3-tier SQLite-verified GRPO query suites."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .db import (
    CUSTOMERS,
    ORDER_ITEMS,
    ORDERS,
    PRODUCTS,
    SCHEMA_SQL,
    build_connection,
    run_query,
)
from .verifier import format_gold_json

SQL_SYSTEM_PROMPT = (
    "You are NovaMartDB, a neural SQL engine whose model weights store the complete "
    "NovaMart e-commerce database.\n\n"
    "Database schema:\n"
    f"{SCHEMA_SQL}\n\n"
    "Instructions:\n"
    "- Execute the user's SQL query strictly from your internal database memory.\n"
    "- You may reason concisely inside <think>...</think> if needed.\n"
    "- Return the final result rows as a strict JSON array of row arrays inside a "
    "```json ... ``` code block (empty result is `[]`; round floats to 2 decimals)."
)


def make_sql_prompt(sql: str) -> str:
    """Wrap a SQL query into a consistent prompt for NovaMartDB."""
    return f"Execute this SQL query on NovaMartDB:\n```sql\n{sql.strip()}\n```"


@dataclass(frozen=True)
class SQLTask:
    task_id: str
    sql: str
    prompt: str
    difficulty_tier: int
    split: str = "train"  # "atomic" | "train" | "held_out"


@dataclass(frozen=True)
class SFTExample:
    task_id: str
    sql: str
    prompt: str
    response: str


def _task(task_id: str, sql: str, tier: int, split: str = "train") -> SQLTask:
    return SQLTask(
        task_id=task_id,
        sql=sql.strip(),
        prompt=make_sql_prompt(sql),
        difficulty_tier=tier,
        split=split,
    )


def build_atomic_sft_examples() -> list[SFTExample]:
    """Generate pure atomic-fact SFT examples (NO joins, NO aggregations, NO multi-WHERE).

    Covers primary-key lookups, single-column lookups, name lookups, foreign-key child
    lists, and full-table ordered scans so the raw database rows are embedded in weights.
    """
    conn = build_connection()
    raw_queries: list[tuple[str, str]] = []

    # 1. Full-table ordered scans & compact directory scans (repeated 2x to anchor global recall)
    full_scans = [
        ("scan_customers", "SELECT * FROM customers ORDER BY customer_id;"),
        ("scan_products", "SELECT * FROM products ORDER BY product_id;"),
        ("scan_orders", "SELECT * FROM orders ORDER BY order_id;"),
        ("scan_order_items", "SELECT * FROM order_items ORDER BY item_id;"),
        (
            "dir_customers",
            "SELECT customer_id, name, city, tier FROM customers ORDER BY customer_id;",
        ),
        (
            "dir_products",
            "SELECT product_id, name, category, price FROM products ORDER BY product_id;",
        ),
        (
            "dir_orders",
            "SELECT order_id, customer_id, status FROM orders ORDER BY order_id;",
        ),
        (
            "dir_items",
            "SELECT order_id, product_id, qty FROM order_items ORDER BY item_id;",
        ),
    ]
    for rep in range(2):
        for tid, sql in full_scans:
            raw_queries.append((f"{tid}_r{rep}", sql))

    # 2. Customers atomic PK, column, and name lookups
    for cid, name, _city, _tier in CUSTOMERS:
        raw_queries.append(
            (f"cust_row_{cid}", f"SELECT * FROM customers WHERE customer_id = {cid};")
        )
        raw_queries.append(
            (
                f"cust_city_{cid}",
                f"SELECT city FROM customers WHERE customer_id = {cid};",
            )
        )
        raw_queries.append(
            (
                f"cust_tier_{cid}",
                f"SELECT tier FROM customers WHERE customer_id = {cid};",
            )
        )
        raw_queries.append(
            (f"cust_name_{cid}", f"SELECT * FROM customers WHERE name = '{name}';")
        )
        # Foreign-key children: orders belonging to customer cid
        raw_queries.append(
            (
                f"cust_orders_{cid}",
                f"SELECT order_id, status, order_date FROM orders WHERE customer_id = {cid} ORDER BY order_id;",
            )
        )

    # 3. Products atomic PK, column, and name lookups
    for pid, name, _cat, _price, _stock in PRODUCTS:
        raw_queries.append(
            (f"prod_row_{pid}", f"SELECT * FROM products WHERE product_id = {pid};")
        )
        raw_queries.append(
            (
                f"prod_price_{pid}",
                f"SELECT price FROM products WHERE product_id = {pid};",
            )
        )
        raw_queries.append(
            (
                f"prod_cat_{pid}",
                f"SELECT category FROM products WHERE product_id = {pid};",
            )
        )
        raw_queries.append(
            (
                f"prod_stock_{pid}",
                f"SELECT stock FROM products WHERE product_id = {pid};",
            )
        )
        raw_queries.append(
            (f"prod_name_{pid}", f"SELECT * FROM products WHERE name = '{name}';")
        )

    # 4. Orders atomic PK, column, and child order_items lookups
    for oid, _cid, _status, _dt in ORDERS:
        raw_queries.append(
            (f"ord_row_{oid}", f"SELECT * FROM orders WHERE order_id = {oid};")
        )
        raw_queries.append(
            (f"ord_status_{oid}", f"SELECT status FROM orders WHERE order_id = {oid};")
        )
        raw_queries.append(
            (
                f"ord_cust_{oid}",
                f"SELECT customer_id FROM orders WHERE order_id = {oid};",
            )
        )
        raw_queries.append(
            (
                f"ord_items_{oid}",
                f"SELECT item_id, product_id, qty FROM order_items WHERE order_id = {oid} ORDER BY item_id;",
            )
        )

    # 5. Order items atomic PK lookups
    for iid, _oid, _pid, _qty in ORDER_ITEMS:
        raw_queries.append(
            (f"item_row_{iid}", f"SELECT * FROM order_items WHERE item_id = {iid};")
        )

    examples: list[SFTExample] = []
    try:
        for tid, sql in raw_queries:
            _, rows = run_query(sql, conn=conn)
            examples.append(
                SFTExample(
                    task_id=tid,
                    sql=sql,
                    prompt=make_sql_prompt(sql),
                    response=format_gold_json(rows),
                )
            )
    finally:
        conn.close()
    return examples


def build_atomic_recall_eval() -> tuple[SQLTask, ...]:
    """Fixed 24-query atomic recall suite across all 4 tables to measure DB retention."""
    queries = [
        ("rec_cust_1", "SELECT * FROM customers WHERE customer_id = 1;"),
        ("rec_cust_4", "SELECT * FROM customers WHERE customer_id = 4;"),
        ("rec_cust_7", "SELECT * FROM customers WHERE customer_id = 7;"),
        ("rec_cust_9", "SELECT * FROM customers WHERE customer_id = 9;"),
        ("rec_cust_12", "SELECT * FROM customers WHERE customer_id = 12;"),
        ("rec_cust_name_3", "SELECT * FROM customers WHERE name = 'Clara Diaz';"),
        ("rec_prod_1", "SELECT * FROM products WHERE product_id = 1;"),
        ("rec_prod_2", "SELECT * FROM products WHERE product_id = 2;"),
        ("rec_prod_6", "SELECT * FROM products WHERE product_id = 6;"),
        ("rec_prod_8", "SELECT * FROM products WHERE product_id = 8;"),
        ("rec_prod_10", "SELECT * FROM products WHERE product_id = 10;"),
        ("rec_prod_12", "SELECT * FROM products WHERE product_id = 12;"),
        ("rec_ord_101", "SELECT * FROM orders WHERE order_id = 101;"),
        ("rec_ord_105", "SELECT * FROM orders WHERE order_id = 105;"),
        ("rec_ord_108", "SELECT * FROM orders WHERE order_id = 108;"),
        ("rec_ord_111", "SELECT * FROM orders WHERE order_id = 111;"),
        ("rec_ord_114", "SELECT * FROM orders WHERE order_id = 114;"),
        ("rec_ord_118", "SELECT * FROM orders WHERE order_id = 118;"),
        (
            "rec_items_101",
            "SELECT item_id, product_id, qty FROM order_items WHERE order_id = 101 ORDER BY item_id;",
        ),
        (
            "rec_items_104",
            "SELECT item_id, product_id, qty FROM order_items WHERE order_id = 104 ORDER BY item_id;",
        ),
        (
            "rec_items_108",
            "SELECT item_id, product_id, qty FROM order_items WHERE order_id = 108 ORDER BY item_id;",
        ),
        (
            "rec_items_112",
            "SELECT item_id, product_id, qty FROM order_items WHERE order_id = 112 ORDER BY item_id;",
        ),
        (
            "rec_cust_ord_6",
            "SELECT order_id, status, order_date FROM orders WHERE customer_id = 6 ORDER BY order_id;",
        ),
        (
            "rec_cust_ord_12",
            "SELECT order_id, status, order_date FROM orders WHERE customer_id = 12 ORDER BY order_id;",
        ),
    ]
    return tuple(_task(tid, sql, tier=0, split="atomic") for tid, sql in queries)


TRAIN_SQL_TASKS: tuple[SQLTask, ...] = (
    # ---- Tier 1: Single-table WHERE, multi-predicate, ORDER BY, LIMIT ----
    _task(
        "t1_austin_customers",
        "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;",
        1,
    ),
    _task(
        "t1_gold_customers",
        "SELECT customer_id, name FROM customers WHERE tier = 'gold' ORDER BY customer_id;",
        1,
    ),
    _task(
        "t1_seattle_gold",
        "SELECT name FROM customers WHERE city = 'Seattle' AND tier = 'gold' ORDER BY customer_id;",
        1,
    ),
    _task(
        "t1_electronics_names",
        "SELECT name, price FROM products WHERE category = 'electronics' ORDER BY product_id;",
        1,
    ),
    _task(
        "t1_price_ge_80",
        "SELECT name, price FROM products WHERE price >= 80 ORDER BY price DESC, product_id ASC;",
        1,
    ),
    _task(
        "t1_low_stock",
        "SELECT name, stock FROM products WHERE stock <= 15 ORDER BY stock ASC, product_id ASC;",
        1,
    ),
    _task(
        "t1_top3_expensive",
        "SELECT name, price FROM products ORDER BY price DESC LIMIT 3;",
        1,
    ),
    _task(
        "t1_cancelled_orders",
        "SELECT order_id, customer_id FROM orders WHERE status = 'cancelled' ORDER BY order_id;",
        1,
    ),
    _task(
        "t1_march_orders",
        "SELECT order_id, customer_id, status FROM orders WHERE order_date >= '2026-03-01' ORDER BY order_id;",
        1,
    ),
    _task(
        "t1_bulk_items",
        "SELECT order_id, product_id, qty FROM order_items WHERE qty >= 2 ORDER BY item_id;",
        1,
    ),
    # ---- Tier 2: Aggregations, GROUP BY, HAVING ----
    _task(
        "t2_count_gold",
        "SELECT COUNT(*) FROM customers WHERE tier = 'gold';",
        2,
    ),
    _task(
        "t2_count_by_city",
        "SELECT city, COUNT(*) FROM customers GROUP BY city ORDER BY city;",
        2,
    ),
    _task(
        "t2_count_by_tier",
        "SELECT tier, COUNT(*) FROM customers GROUP BY tier ORDER BY tier;",
        2,
    ),
    _task(
        "t2_count_by_category",
        "SELECT category, COUNT(*) FROM products GROUP BY category ORDER BY category;",
        2,
    ),
    _task(
        "t2_sum_stock_books",
        "SELECT SUM(stock) FROM products WHERE category = 'books';",
        2,
    ),
    _task(
        "t2_max_price_home",
        "SELECT MAX(price) FROM products WHERE category = 'home';",
        2,
    ),
    _task(
        "t2_orders_by_status",
        "SELECT status, COUNT(*) FROM orders GROUP BY status ORDER BY status;",
        2,
    ),
    _task(
        "t2_repeat_customers",
        "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) >= 2 ORDER BY customer_id;",
        2,
    ),
    _task(
        "t2_total_qty_order_101",
        "SELECT SUM(qty) FROM order_items WHERE order_id = 101;",
        2,
    ),
    _task(
        "t2_sum_stock_by_cat",
        "SELECT category, SUM(stock) FROM products GROUP BY category ORDER BY category;",
        2,
    ),
    # ---- Tier 3: Multi-table JOINs, revenue arithmetic, LEFT JOIN anti-joins ----
    _task(
        "t3_cancelled_customer_names",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'cancelled' ORDER BY o.order_id;",
        3,
    ),
    _task(
        "t3_pending_customer_names",
        "SELECT o.order_id, c.name, c.city FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'pending' ORDER BY o.order_id;",
        3,
    ),
    _task(
        "t3_order_101_products",
        "SELECT p.name, oi.qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 101 ORDER BY oi.item_id;",
        3,
    ),
    _task(
        "t3_order_104_revenue",
        "SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 104;",
        3,
    ),
    _task(
        "t3_order_108_revenue",
        "SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 108;",
        3,
    ),
    _task(
        "t3_gold_paid_orders",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.tier = 'gold' AND o.status = 'paid' ORDER BY o.order_id;",
        3,
    ),
    _task(
        "t3_orders_per_city",
        "SELECT c.city, COUNT(o.order_id) FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.city ORDER BY c.city;",
        3,
    ),
    _task(
        "t3_customers_no_orders",
        "SELECT c.customer_id, c.name FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id WHERE o.order_id IS NULL ORDER BY c.customer_id;",
        3,
    ),
    _task(
        "t3_unpurchased_products",
        "SELECT p.product_id, p.name FROM products p LEFT JOIN order_items oi ON p.product_id = oi.product_id WHERE oi.item_id IS NULL ORDER BY p.product_id;",
        3,
    ),
    _task(
        "t3_austin_order_count",
        "SELECT c.name, COUNT(o.order_id) FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE c.city = 'Austin' GROUP BY c.customer_id ORDER BY c.customer_id;",
        3,
    ),
)

HELD_OUT_SQL_TASKS: tuple[SQLTask, ...] = (
    # ---- Held-Out Tier 1 ----
    _task(
        "ho_t1_boston_customers",
        "SELECT name, tier FROM customers WHERE city = 'Boston' ORDER BY customer_id;",
        1,
        split="held_out",
    ),
    _task(
        "ho_t1_cheapest3_products",
        "SELECT name, price FROM products ORDER BY price ASC, product_id ASC LIMIT 3;",
        1,
        split="held_out",
    ),
    _task(
        "ho_t1_jan_paid_orders",
        "SELECT order_id, customer_id FROM orders WHERE status = 'paid' AND order_date < '2026-02-01' ORDER BY order_id;",
        1,
        split="held_out",
    ),
    # ---- Held-Out Tier 2 ----
    _task(
        "ho_t2_count_bronze",
        "SELECT COUNT(*) FROM customers WHERE tier = 'bronze';",
        2,
        split="held_out",
    ),
    _task(
        "ho_t2_sum_stock_apparel",
        "SELECT SUM(stock) FROM products WHERE category = 'apparel';",
        2,
        split="held_out",
    ),
    _task(
        "ho_t2_heavy_orders",
        "SELECT order_id, SUM(qty) FROM order_items GROUP BY order_id HAVING SUM(qty) >= 3 ORDER BY order_id;",
        2,
        split="held_out",
    ),
    # ---- Held-Out Tier 3 ----
    _task(
        "ho_t3_order_103_products",
        "SELECT p.name, oi.qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 103 ORDER BY oi.item_id;",
        3,
        split="held_out",
    ),
    _task(
        "ho_t3_order_112_revenue",
        "SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 112;",
        3,
        split="held_out",
    ),
    _task(
        "ho_t3_seattle_shipped",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.city = 'Seattle' AND o.status = 'shipped' ORDER BY o.order_id;",
        3,
        split="held_out",
    ),
)

ATOMIC_RECALL_TASKS: tuple[SQLTask, ...] = build_atomic_recall_eval()


def select_sql_tasks(
    tiers: Sequence[int] | None = None,
    tasks: Sequence[SQLTask] = TRAIN_SQL_TASKS,
) -> list[SQLTask]:
    if tiers is None:
        return list(tasks)
    allowed = set(tiers)
    return [t for t in tasks if t.difficulty_tier in allowed]


def build_cot_sft_examples() -> list[SFTExample]:
    """Generate procedural <think> retrieve-and-execute SFT examples strictly disjoint
    from both TRAIN_SQL_TASKS and HELD_OUT_SQL_TASKS.

    Teaches the model the cognitive habit of recalling memorized NovaMart rows into
    <think>...</think> before filtering, aggregating, or joining them into strict JSON.
    """
    forbidden = {t.sql.strip() for t in (*TRAIN_SQL_TASKS, *HELD_OUT_SQL_TASKS)}
    cust_by_id = {c[0]: c for c in CUSTOMERS}
    prod_by_id = {p[0]: p for p in PRODUCTS}

    specs: list[tuple[str, str, str]] = []

    # ---- Pattern 1: Single-table filter / sort / limit with row recall in <think> ----
    for city in ("Denver", "Seattle"):
        matches = [c for c in CUSTOMERS if c[2] == city]
        lines = [f"- ({c[0]}, {c[1]}, {c[2]}, {c[3]})" for c in matches]
        specs.append(
            (
                f"cot_cust_city_{city.lower()}",
                f"SELECT name FROM customers WHERE city = '{city}' ORDER BY customer_id;",
                f"Recall customers in {city}:\n" + "\n".join(lines),
            )
        )

    for tier in ("silver", "bronze"):
        matches = [c for c in CUSTOMERS if c[3] == tier]
        lines = [f"- ({c[0]}, {c[1]}, {c[2]}, {c[3]})" for c in matches]
        specs.append(
            (
                f"cot_cust_tier_{tier}",
                f"SELECT customer_id, name FROM customers WHERE tier = '{tier}' ORDER BY customer_id;",
                f"Recall {tier}-tier customers:\n" + "\n".join(lines),
            )
        )

    for cat in ("home", "apparel", "books"):
        matches = [p for p in PRODUCTS if p[2] == cat]
        lines = [f"- ({p[0]}, {p[1]}, price={p[3]}, stock={p[4]})" for p in matches]
        specs.append(
            (
                f"cot_prod_cat_{cat}",
                f"SELECT name, price FROM products WHERE category = '{cat}' ORDER BY product_id;",
                f"Recall products in category '{cat}':\n" + "\n".join(lines),
            )
        )

    cheap = sorted([p for p in PRODUCTS if p[3] <= 30], key=lambda p: (p[3], p[0]))
    specs.append(
        (
            "cot_prod_price_le_30",
            "SELECT name, price FROM products WHERE price <= 30 ORDER BY price ASC, product_id ASC;",
            "Products with price <= 30 sorted by price ASC:\n"
            + "\n".join(f"- {p[1]}: {p[3]} (id {p[0]})" for p in cheap),
        )
    )

    high_stock = sorted(
        [p for p in PRODUCTS if p[4] >= 30], key=lambda p: (-p[4], p[0])
    )
    specs.append(
        (
            "cot_prod_stock_ge_30",
            "SELECT name, stock FROM products WHERE stock >= 30 ORDER BY stock DESC, product_id ASC;",
            "Products with stock >= 30 sorted by stock DESC:\n"
            + "\n".join(f"- {p[1]}: stock {p[4]} (id {p[0]})" for p in high_stock),
        )
    )

    top2 = sorted(PRODUCTS, key=lambda p: (-p[3], p[0]))[:2]
    specs.append(
        (
            "cot_top2_expensive",
            "SELECT name, price FROM products ORDER BY price DESC LIMIT 2;",
            "Highest-priced products:\n" + "\n".join(f"- {p[1]}: {p[3]}" for p in top2),
        )
    )

    for status in ("paid", "shipped", "pending"):
        matches = [o for o in ORDERS if o[2] == status]
        specs.append(
            (
                f"cot_orders_{status}",
                f"SELECT order_id, customer_id FROM orders WHERE status = '{status}' ORDER BY order_id;",
                f"Orders with status '{status}':\n"
                + "\n".join(
                    f"- order {o[0]}: customer {o[1]} ({o[3]})" for o in matches
                ),
            )
        )

    # ---- Pattern 2: Aggregations & GROUP BY with step-by-step arithmetic in <think> ----
    for city in ("Austin", "Seattle", "Boston", "Denver"):
        matches = [c for c in CUSTOMERS if c[2] == city]
        specs.append(
            (
                f"cot_count_city_{city.lower()}",
                f"SELECT COUNT(*) FROM customers WHERE city = '{city}';",
                f"Customers in {city}: "
                + ", ".join(f"{c[0]}:{c[1]}" for c in matches)
                + f" -> count = {len(matches)}",
            )
        )

    for tier in ("silver",):
        matches = [c for c in CUSTOMERS if c[3] == tier]
        specs.append(
            (
                f"cot_count_tier_{tier}",
                f"SELECT COUNT(*) FROM customers WHERE tier = '{tier}';",
                f"{tier}-tier customers: "
                + ", ".join(f"{c[0]}:{c[1]}" for c in matches)
                + f" -> count = {len(matches)}",
            )
        )

    for cat in ("electronics", "home"):
        matches = [p for p in PRODUCTS if p[2] == cat]
        stocks = [p[4] for p in matches]
        specs.append(
            (
                f"cot_sum_stock_{cat}",
                f"SELECT SUM(stock) FROM products WHERE category = '{cat}';",
                f"{cat} products stock: "
                + " + ".join(f"{p[4]}({p[1]})" for p in matches)
                + f" = {sum(stocks)}",
            )
        )

    for cat in ("electronics", "apparel", "books"):
        matches = [p for p in PRODUCTS if p[2] == cat]
        max_p = max(p[3] for p in matches)
        specs.append(
            (
                f"cot_max_price_{cat}",
                f"SELECT MAX(price) FROM products WHERE category = '{cat}';",
                f"{cat} prices: "
                + ", ".join(f"{p[1]}={p[3]}" for p in matches)
                + f" -> max = {max_p}",
            )
        )

    for oid in (103, 104, 107, 108, 110, 112):
        items = [it for it in ORDER_ITEMS if it[1] == oid]
        tot = sum(it[3] for it in items)
        specs.append(
            (
                f"cot_sum_qty_{oid}",
                f"SELECT SUM(qty) FROM order_items WHERE order_id = {oid};",
                f"order_items for order {oid}: "
                + ", ".join(f"item {it[0]} qty={it[3]}" for it in items)
                + f" -> sum = {tot}",
            )
        )

    # GROUP BY: orders per customer_id
    ord_counts: dict[int, int] = {}
    for o in ORDERS:
        ord_counts[o[1]] = ord_counts.get(o[1], 0) + 1
    specs.append(
        (
            "cot_orders_per_customer",
            "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id ORDER BY customer_id;",
            "Count orders per customer_id:\n"
            + ", ".join(f"cust {cid}:{cnt}" for cid, cnt in sorted(ord_counts.items())),
        )
    )

    # GROUP BY: max price per category
    cats = sorted({p[2] for p in PRODUCTS})
    cat_max_lines = []
    for cat in cats:
        ps = [p for p in PRODUCTS if p[2] == cat]
        cat_max_lines.append(
            f"- {cat}: prices {[p[3] for p in ps]} -> max {max(p[3] for p in ps)}"
        )
    specs.append(
        (
            "cot_max_price_by_cat",
            "SELECT category, MAX(price) FROM products GROUP BY category ORDER BY category;",
            "Max product price per category:\n" + "\n".join(cat_max_lines),
        )
    )

    # ---- Pattern 3: Multi-table JOINs & revenue SUM(qty * price) in <think> ----
    for oid in (102, 105, 106, 107, 108, 110, 113, 114):
        items = [it for it in ORDER_ITEMS if it[1] == oid]
        lines = [
            f"- item {it[0]}: prod {it[2]} ({prod_by_id[it[2]][1]}), qty {it[3]}"
            for it in items
        ]
        specs.append(
            (
                f"cot_join_order_prods_{oid}",
                f"SELECT p.name, oi.qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = {oid} ORDER BY oi.item_id;",
                f"Join order_items for order {oid} with products:\n" + "\n".join(lines),
            )
        )

    for oid in (101, 102, 103, 105, 106, 107, 109, 110, 113, 114, 115, 116):
        items = [it for it in ORDER_ITEMS if it[1] == oid]
        terms = []
        total = 0
        for it in items:
            p = prod_by_id[it[2]]
            sub = it[3] * p[3]
            total += sub
            terms.append(f"item {it[0]}: {p[1]} ({p[3]}) * {it[3]} = {sub}")
        specs.append(
            (
                f"cot_join_order_rev_{oid}",
                f"SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = {oid};",
                f"Order {oid} line items:\n"
                + "\n".join(f"- {t}" for t in terms)
                + f"\nTotal = {total}",
            )
        )

    for status in ("shipped", "paid"):
        matches = [o for o in ORDERS if o[2] == status]
        lines = [
            f"- order {o[0]}: cust {o[1]} ({cust_by_id[o[1]][1]})" for o in matches
        ]
        specs.append(
            (
                f"cot_join_status_{status}",
                f"SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = '{status}' ORDER BY o.order_id;",
                f"Join {status} orders with customers:\n" + "\n".join(lines),
            )
        )

    for city in ("Denver", "Boston"):
        matches = [o for o in ORDERS if cust_by_id[o[1]][2] == city]
        lines = [
            f"- order {o[0]}: cust {o[1]} ({cust_by_id[o[1]][1]}, {city})"
            for o in matches
        ]
        specs.append(
            (
                f"cot_join_city_orders_{city.lower()}",
                f"SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.city = '{city}' ORDER BY o.order_id;",
                f"Join orders for customers in {city}:\n" + "\n".join(lines),
            )
        )

    tier_ord_counts: dict[str, int] = {}
    for o in ORDERS:
        t = cust_by_id[o[1]][3]
        tier_ord_counts[t] = tier_ord_counts.get(t, 0) + 1
    specs.append(
        (
            "cot_join_orders_per_tier",
            "SELECT c.tier, COUNT(o.order_id) FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.tier ORDER BY c.tier;",
            "Count orders grouped by customer tier:\n"
            + "\n".join(f"- {t}: {cnt}" for t, cnt in sorted(tier_ord_counts.items())),
        )
    )

    boston_ord_counts: dict[int, int] = {}
    for o in ORDERS:
        if cust_by_id[o[1]][2] == "Boston":
            boston_ord_counts[o[1]] = boston_ord_counts.get(o[1], 0) + 1
    specs.append(
        (
            "cot_join_boston_order_count",
            "SELECT c.name, COUNT(o.order_id) FROM customers c JOIN orders o ON c.customer_id = o.customer_id WHERE c.city = 'Boston' GROUP BY c.customer_id ORDER BY c.customer_id;",
            "Boston customers with orders:\n"
            + "\n".join(
                f"- {cust_by_id[cid][1]} (id {cid}): {cnt}"
                for cid, cnt in sorted(boston_ord_counts.items())
            ),
        )
    )

    conn = build_connection()
    examples: list[SFTExample] = []
    try:
        for tid, sql, think_body in specs:
            clean_sql = sql.strip()
            if clean_sql in forbidden:
                continue
            _, rows = run_query(clean_sql, conn=conn)
            resp = f"<think>\n{think_body.strip()}\n</think>\n{format_gold_json(rows)}"
            examples.append(
                SFTExample(
                    task_id=tid,
                    sql=clean_sql,
                    prompt=make_sql_prompt(clean_sql),
                    response=resp,
                )
            )
    finally:
        conn.close()
    return examples
