"""Natural-language business Q&A layer over NovaMartDB (NL -> SQL plan -> weight recall -> JSON)."""

from __future__ import annotations

import re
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
from .tasks import SFTExample, SQLTask
from .verifier import format_gold_json

NL_SYSTEM_PROMPT = (
    "You are NovaMartDB, an enterprise assistant whose model weights store the complete "
    "NovaMart e-commerce database.\n\n"
    "Database schema:\n"
    f"{SCHEMA_SQL}\n\n"
    "Instructions:\n"
    "- Answer the user's business question strictly from your internal database memory.\n"
    "- Inside <think>...</think>, first write `SQL plan: <SELECT ...>` translating the "
    "request into SQL, then recall the relevant rows from your weights and compute the result.\n"
    "- After </think>, write one concise plain-English sentence summarizing the answer, "
    "followed by the exact result rows as a strict JSON array of row arrays inside a "
    "```json ... ``` code block (empty result is `[]`; round floats to 2 decimals)."
)

_SQL_PLAN_RE = re.compile(r"SQL\s+plan:\s*(.+?)(?:\r?\n|$)", re.IGNORECASE)


def make_nl_prompt(question: str) -> str:
    """Wrap a plain-English business question (no SQL shown to the model)."""
    return f"Business question about NovaMart:\n{question.strip()}"


def extract_sql_plan(completion: str) -> str | None:
    """Extract the model's internal `SQL plan: ...` statement from its `<think>` trace."""
    m = _SQL_PLAN_RE.search(completion)
    if not m:
        return None
    plan = m.group(1).strip().strip("`").strip()
    return plan if plan else None


@dataclass(frozen=True)
class NLTask:
    """Natural-language business task paired with its hidden SQLite oracle query."""

    task_id: str
    question: str
    sql: str  # Hidden oracle SQL used strictly by the verifier (never shown in prompt)
    prompt: str
    difficulty_tier: int
    split: str = "train"  # "train" | "held_out"

    def as_sql_task(self) -> SQLTask:
        return SQLTask(
            task_id=self.task_id,
            sql=self.sql,
            prompt=self.prompt,
            difficulty_tier=self.difficulty_tier,
            split=self.split,
        )


def _nl_task(
    task_id: str, question: str, oracle_sql: str, tier: int, split: str = "train"
) -> NLTask:
    return NLTask(
        task_id=task_id,
        question=question.strip(),
        sql=oracle_sql.strip(),
        prompt=make_nl_prompt(question),
        difficulty_tier=tier,
        split=split,
    )


TRAIN_NL_TASKS: tuple[NLTask, ...] = (
    # ---- Tier 1: Natural-language single-table filters, projections, sorting, limits ----
    _nl_task(
        "nl_t1_austin_names",
        "List the names of all NovaMart customers who live in Austin, ordered by customer_id.",
        "SELECT name FROM customers WHERE city = 'Austin' ORDER BY customer_id;",
        1,
    ),
    _nl_task(
        "nl_t1_gold_members",
        "Which customers are in the gold tier? Return their customer_id and name ordered by customer_id.",
        "SELECT customer_id, name FROM customers WHERE tier = 'gold' ORDER BY customer_id;",
        1,
    ),
    _nl_task(
        "nl_t1_seattle_gold",
        "Who are our gold-tier customers in Seattle? Return their names ordered by customer_id.",
        "SELECT name FROM customers WHERE city = 'Seattle' AND tier = 'gold' ORDER BY customer_id;",
        1,
    ),
    _nl_task(
        "nl_t1_electronics_catalog",
        "Show the name and price of every product in the electronics category, ordered by product_id.",
        "SELECT name, price FROM products WHERE category = 'electronics' ORDER BY product_id;",
        1,
    ),
    _nl_task(
        "nl_t1_premium_products",
        "Which products cost $80 or more? Return name and price sorted from highest price to lowest (tie-break by product_id ascending).",
        "SELECT name, price FROM products WHERE price >= 80 ORDER BY price DESC, product_id ASC;",
        1,
    ),
    _nl_task(
        "nl_t1_low_inventory",
        "Which products have 15 or fewer units left in stock? Return name and stock sorted by stock ascending, then product_id ascending.",
        "SELECT name, stock FROM products WHERE stock <= 15 ORDER BY stock ASC, product_id ASC;",
        1,
    ),
    _nl_task(
        "nl_t1_top3_priciest",
        "What are the 3 most expensive products we sell? Return name and price ordered by price descending.",
        "SELECT name, price FROM products ORDER BY price DESC LIMIT 3;",
        1,
    ),
    _nl_task(
        "nl_t1_cancelled_orders",
        "List the order_id and customer_id for every cancelled order, ordered by order_id.",
        "SELECT order_id, customer_id FROM orders WHERE status = 'cancelled' ORDER BY order_id;",
        1,
    ),
    # ---- Tier 2: Natural-language counts, sums, maxima, GROUP BY, HAVING ----
    _nl_task(
        "nl_t2_count_gold",
        "How many gold-tier customers does NovaMart have? Return the count.",
        "SELECT COUNT(*) FROM customers WHERE tier = 'gold';",
        2,
    ),
    _nl_task(
        "nl_t2_customers_per_city",
        "How many customers do we have in each city? Return city and customer count ordered alphabetically by city.",
        "SELECT city, COUNT(*) FROM customers GROUP BY city ORDER BY city;",
        2,
    ),
    _nl_task(
        "nl_t2_products_per_category",
        "Give a breakdown of how many products are in each category, returning category and count ordered by category.",
        "SELECT category, COUNT(*) FROM products GROUP BY category ORDER BY category;",
        2,
    ),
    _nl_task(
        "nl_t2_books_stock",
        "What is the total stock across all products in the books category?",
        "SELECT SUM(stock) FROM products WHERE category = 'books';",
        2,
    ),
    _nl_task(
        "nl_t2_max_home_price",
        "What is the highest price among products in the home category?",
        "SELECT MAX(price) FROM products WHERE category = 'home';",
        2,
    ),
    _nl_task(
        "nl_t2_orders_by_status",
        "Count how many orders exist for each order status, returning status and count ordered by status.",
        "SELECT status, COUNT(*) FROM orders GROUP BY status ORDER BY status;",
        2,
    ),
    _nl_task(
        "nl_t2_repeat_buyers",
        "Which customers have placed at least 2 orders? Return customer_id and order count ordered by customer_id.",
        "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id HAVING COUNT(*) >= 2 ORDER BY customer_id;",
        2,
    ),
    _nl_task(
        "nl_t2_order_101_units",
        "How many total units were ordered in order 101?",
        "SELECT SUM(qty) FROM order_items WHERE order_id = 101;",
        2,
    ),
    # ---- Tier 3: Natural-language multi-table joins, revenue, anti-joins ----
    _nl_task(
        "nl_t3_who_cancelled",
        "Which customers placed cancelled orders? Return order_id and customer name ordered by order_id.",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'cancelled' ORDER BY o.order_id;",
        3,
    ),
    _nl_task(
        "nl_t3_who_pending",
        "List every pending order with its order_id, customer name, and customer city, ordered by order_id.",
        "SELECT o.order_id, c.name, c.city FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'pending' ORDER BY o.order_id;",
        3,
    ),
    _nl_task(
        "nl_t3_order_101_items",
        "What products and quantities were included in order 101? Return product name and qty ordered by item_id.",
        "SELECT p.name, oi.qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 101 ORDER BY oi.item_id;",
        3,
    ),
    _nl_task(
        "nl_t3_order_104_revenue",
        "What was the total dollar revenue (sum of qty * price) for order 104?",
        "SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 104;",
        3,
    ),
    _nl_task(
        "nl_t3_order_108_revenue",
        "Calculate the total revenue (sum of qty * price) generated by order 108.",
        "SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 108;",
        3,
    ),
    _nl_task(
        "nl_t3_gold_paid",
        "Which paid orders belong to gold-tier customers? Return order_id and customer name ordered by order_id.",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.tier = 'gold' AND o.status = 'paid' ORDER BY o.order_id;",
        3,
    ),
    _nl_task(
        "nl_t3_inactive_customers",
        "Which customers have never placed any order? Return customer_id and name ordered by customer_id.",
        "SELECT c.customer_id, c.name FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id WHERE o.order_id IS NULL ORDER BY c.customer_id;",
        3,
    ),
    _nl_task(
        "nl_t3_unsold_products",
        "Which products have never been purchased in any order? Return product_id and name ordered by product_id.",
        "SELECT p.product_id, p.name FROM products p LEFT JOIN order_items oi ON p.product_id = oi.product_id WHERE oi.item_id IS NULL ORDER BY p.product_id;",
        3,
    ),
)

HELD_OUT_NL_TASKS: tuple[NLTask, ...] = (
    # ---- Held-Out Unseen Tier 1 ----
    _nl_task(
        "nl_ho_t1_boston_customers",
        "Who are our customers in Boston and what are their membership tiers? Return name and tier ordered by customer_id.",
        "SELECT name, tier FROM customers WHERE city = 'Boston' ORDER BY customer_id;",
        1,
        split="held_out",
    ),
    _nl_task(
        "nl_ho_t1_cheapest3",
        "What are our 3 cheapest products? Return name and price ordered by price ascending, then product_id ascending.",
        "SELECT name, price FROM products ORDER BY price ASC, product_id ASC LIMIT 3;",
        1,
        split="held_out",
    ),
    _nl_task(
        "nl_ho_t1_jan_paid",
        "Which orders were paid in January 2026 (order_date before 2026-02-01)? Return order_id and customer_id ordered by order_id.",
        "SELECT order_id, customer_id FROM orders WHERE status = 'paid' AND order_date < '2026-02-01' ORDER BY order_id;",
        1,
        split="held_out",
    ),
    # ---- Held-Out Unseen Tier 2 ----
    _nl_task(
        "nl_ho_t2_count_bronze",
        "How many bronze-tier customers are in our database?",
        "SELECT COUNT(*) FROM customers WHERE tier = 'bronze';",
        2,
        split="held_out",
    ),
    _nl_task(
        "nl_ho_t2_apparel_stock",
        "How many total units of apparel products do we currently have in stock?",
        "SELECT SUM(stock) FROM products WHERE category = 'apparel';",
        2,
        split="held_out",
    ),
    _nl_task(
        "nl_ho_t2_heavy_orders",
        "Which orders contain a total quantity of 3 or more items? Return order_id and total quantity ordered by order_id.",
        "SELECT order_id, SUM(qty) FROM order_items GROUP BY order_id HAVING SUM(qty) >= 3 ORDER BY order_id;",
        2,
        split="held_out",
    ),
    # ---- Held-Out Unseen Tier 3 ----
    _nl_task(
        "nl_ho_t3_order_103_items",
        "What products and quantities are in order 103? Return product name and qty ordered by item_id.",
        "SELECT p.name, oi.qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 103 ORDER BY oi.item_id;",
        3,
        split="held_out",
    ),
    _nl_task(
        "nl_ho_t3_order_112_revenue",
        "How much total revenue (sum of qty * price) did order 112 bring in?",
        "SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = 112;",
        3,
        split="held_out",
    ),
    _nl_task(
        "nl_ho_t3_seattle_shipped",
        "Which shipped orders were placed by Seattle customers? Return order_id and customer name ordered by order_id.",
        "SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.city = 'Seattle' AND o.status = 'shipped' ORDER BY o.order_id;",
        3,
        split="held_out",
    ),
)


def build_nl_sft_examples() -> list[SFTExample]:
    """Generate NL -> `<think>SQL plan + recall</think>` + English + strict JSON SFT examples.

    Strictly SQL-disjoint from both TRAIN_NL_TASKS and HELD_OUT_NL_TASKS so generalization
    to unseen NL phrasings and unseen SQL queries is measured cleanly.
    """
    forbidden_sql = {t.sql.strip() for t in (*TRAIN_NL_TASKS, *HELD_OUT_NL_TASKS)}
    cust_by_id = {c[0]: c for c in CUSTOMERS}
    prod_by_id = {p[0]: p for p in PRODUCTS}

    # (task_id, question, sql, think_body, english_summary)
    specs: list[tuple[str, str, str, str, str]] = []

    # ---- 1. Natural-language atomic fact lookups ----
    for cid, name, city, tier in CUSTOMERS:
        specs.append(
            (
                f"nl_sft_cust_city_{cid}",
                f"Which city does customer {name} live in?",
                f"SELECT city FROM customers WHERE name = '{name}';",
                f"Customer {name} (id {cid}) is in {city}, tier {tier}.",
                f"{name} lives in {city}.",
            )
        )
        specs.append(
            (
                f"nl_sft_cust_info_{cid}",
                f"Give me the full customer record for customer_id {cid}.",
                f"SELECT * FROM customers WHERE customer_id = {cid};",
                f"Recall customers[{cid}]: ({cid}, {name}, {city}, {tier}).",
                f"Customer {cid} is {name} ({city}, {tier} tier).",
            )
        )

    for pid, name, cat, price, stock in PRODUCTS:
        specs.append(
            (
                f"nl_sft_prod_price_{pid}",
                f"How much does {name} cost?",
                f"SELECT price FROM products WHERE name = '{name}';",
                f"Recall product '{name}' (id {pid}, {cat}): price = {price}, stock = {stock}.",
                f"{name} costs ${price}.",
            )
        )
        specs.append(
            (
                f"nl_sft_prod_stock_{pid}",
                f"How many units of product_id {pid} ({name}) are in stock?",
                f"SELECT stock FROM products WHERE product_id = {pid};",
                f"Recall products[{pid}] ({name}): stock = {stock}.",
                f"There are {stock} units of {name} in stock.",
            )
        )

    for oid, cid, status, dt in ORDERS:
        cname = cust_by_id[cid][1]
        specs.append(
            (
                f"nl_sft_ord_status_{oid}",
                f"What is the current status of order {oid}?",
                f"SELECT status FROM orders WHERE order_id = {oid};",
                f"Recall orders[{oid}]: customer {cid} ({cname}), status = '{status}', date = {dt}.",
                f"Order {oid} is currently {status}.",
            )
        )

    # ---- 2. Disjoint NL single-table filters / sorts / limits ----
    for city in ("Denver", "Seattle"):
        matches = [c for c in CUSTOMERS if c[2] == city]
        names_str = ", ".join(c[1] for c in matches)
        specs.append(
            (
                f"nl_sft_city_{city.lower()}",
                f"List the names of all customers living in {city}, ordered by customer_id.",
                f"SELECT name FROM customers WHERE city = '{city}' ORDER BY customer_id;",
                f"Customers in {city}: " + ", ".join(f"{c[0]}:{c[1]}" for c in matches),
                f"Our {city} customers are {names_str}.",
            )
        )

    for tier in ("silver", "bronze"):
        matches = [c for c in CUSTOMERS if c[3] == tier]
        specs.append(
            (
                f"nl_sft_tier_{tier}",
                f"Which customers are in the {tier} tier? Return customer_id and name ordered by customer_id.",
                f"SELECT customer_id, name FROM customers WHERE tier = '{tier}' ORDER BY customer_id;",
                f"{tier}-tier customers: "
                + ", ".join(f"({c[0]}, {c[1]})" for c in matches),
                f"There are {len(matches)} {tier}-tier customers.",
            )
        )

    for cat in ("home", "apparel", "books"):
        matches = [p for p in PRODUCTS if p[2] == cat]
        specs.append(
            (
                f"nl_sft_cat_{cat}",
                f"Show the name and price of all products in the {cat} category, ordered by product_id.",
                f"SELECT name, price FROM products WHERE category = '{cat}' ORDER BY product_id;",
                f"{cat} products: "
                + ", ".join(f"({p[0]}:{p[1]}, ${p[3]})" for p in matches),
                f"Listed {len(matches)} products in {cat}.",
            )
        )

    cheap = sorted([p for p in PRODUCTS if p[3] <= 30], key=lambda p: (p[3], p[0]))
    specs.append(
        (
            "nl_sft_price_le_30",
            "Which products cost $30 or less? Return name and price sorted by price ascending, then product_id ascending.",
            "SELECT name, price FROM products WHERE price <= 30 ORDER BY price ASC, product_id ASC;",
            "Products with price <= 30: " + ", ".join(f"{p[1]}=${p[3]}" for p in cheap),
            f"{len(cheap)} products cost $30 or less.",
        )
    )

    high_stock = sorted(
        [p for p in PRODUCTS if p[4] >= 30], key=lambda p: (-p[4], p[0])
    )
    specs.append(
        (
            "nl_sft_stock_ge_30",
            "Which products have at least 30 units in stock? Return name and stock sorted by stock descending, then product_id ascending.",
            "SELECT name, stock FROM products WHERE stock >= 30 ORDER BY stock DESC, product_id ASC;",
            "Products with stock >= 30: "
            + ", ".join(f"{p[1]}={p[4]}" for p in high_stock),
            f"{len(high_stock)} products have 30 or more units in stock.",
        )
    )

    top2 = sorted(PRODUCTS, key=lambda p: (-p[3], p[0]))[:2]
    specs.append(
        (
            "nl_sft_top2",
            "What are the 2 most expensive products in our catalog? Return name and price ordered by price descending.",
            "SELECT name, price FROM products ORDER BY price DESC LIMIT 2;",
            "Top 2 prices: " + ", ".join(f"{p[1]} (${p[3]})" for p in top2),
            f"The two priciest products are {top2[0][1]} and {top2[1][1]}.",
        )
    )

    for status in ("paid", "shipped", "pending"):
        matches = [o for o in ORDERS if o[2] == status]
        specs.append(
            (
                f"nl_sft_orders_{status}",
                f"Show the order_id and customer_id for all {status} orders, ordered by order_id.",
                f"SELECT order_id, customer_id FROM orders WHERE status = '{status}' ORDER BY order_id;",
                f"{status} orders: "
                + ", ".join(f"({o[0]}, cust {o[1]})" for o in matches),
                f"There are {len(matches)} {status} orders.",
            )
        )

    # ---- 3. Disjoint NL aggregations & GROUP BY ----
    for city in ("Austin", "Seattle", "Boston", "Denver"):
        matches = [c for c in CUSTOMERS if c[2] == city]
        specs.append(
            (
                f"nl_sft_count_city_{city.lower()}",
                f"How many NovaMart customers live in {city}?",
                f"SELECT COUNT(*) FROM customers WHERE city = '{city}';",
                f"{city} customers: "
                + ", ".join(c[1] for c in matches)
                + f" -> count = {len(matches)}",
                f"NovaMart has {len(matches)} customers in {city}.",
            )
        )

    silver_c = [c for c in CUSTOMERS if c[3] == "silver"]
    specs.append(
        (
            "nl_sft_count_silver",
            "How many silver-tier customers do we have?",
            "SELECT COUNT(*) FROM customers WHERE tier = 'silver';",
            "Silver customers: "
            + ", ".join(c[1] for c in silver_c)
            + f" -> count = {len(silver_c)}",
            f"There are {len(silver_c)} silver-tier customers.",
        )
    )

    for cat in ("electronics", "home"):
        matches = [p for p in PRODUCTS if p[2] == cat]
        tot = sum(p[4] for p in matches)
        specs.append(
            (
                f"nl_sft_sum_stock_{cat}",
                f"What is the total inventory stock across all {cat} products?",
                f"SELECT SUM(stock) FROM products WHERE category = '{cat}';",
                f"{cat} stock: "
                + " + ".join(f"{p[4]}({p[1]})" for p in matches)
                + f" = {tot}",
                f"Total {cat} stock is {tot} units.",
            )
        )

    for cat in ("electronics", "apparel", "books"):
        matches = [p for p in PRODUCTS if p[2] == cat]
        mx = max(p[3] for p in matches)
        specs.append(
            (
                f"nl_sft_max_price_{cat}",
                f"What is the highest price of any product in the {cat} category?",
                f"SELECT MAX(price) FROM products WHERE category = '{cat}';",
                f"{cat} prices: "
                + ", ".join(f"{p[1]}={p[3]}" for p in matches)
                + f" -> max = {mx}",
                f"The maximum price in {cat} is ${mx}.",
            )
        )

    for oid in (103, 104, 107, 108, 110, 112):
        items = [it for it in ORDER_ITEMS if it[1] == oid]
        tot = sum(it[3] for it in items)
        specs.append(
            (
                f"nl_sft_sum_qty_{oid}",
                f"How many total units were ordered in order {oid}?",
                f"SELECT SUM(qty) FROM order_items WHERE order_id = {oid};",
                f"order {oid} items: "
                + ", ".join(f"item {it[0]} qty={it[3]}" for it in items)
                + f" -> sum = {tot}",
                f"Order {oid} contains {tot} total units.",
            )
        )

    cats = sorted({p[2] for p in PRODUCTS})
    cat_max = [f"{cat}:{max(p[3] for p in PRODUCTS if p[2] == cat)}" for cat in cats]
    specs.append(
        (
            "nl_sft_max_by_cat",
            "What is the maximum product price in each category? Return category and max price ordered by category.",
            "SELECT category, MAX(price) FROM products GROUP BY category ORDER BY category;",
            "Max price per category: " + ", ".join(cat_max),
            "Computed the maximum price for every category.",
        )
    )

    # ---- 4. Disjoint NL multi-table JOINs & revenue ----
    for oid in (102, 105, 106, 107, 108, 110, 113, 114):
        items = [it for it in ORDER_ITEMS if it[1] == oid]
        lines = [
            f"- item {it[0]}: {prod_by_id[it[2]][1]} (qty {it[3]})" for it in items
        ]
        specs.append(
            (
                f"nl_sft_join_items_{oid}",
                f"What products and quantities are in order {oid}? Return product name and qty ordered by item_id.",
                f"SELECT p.name, oi.qty FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = {oid} ORDER BY oi.item_id;",
                f"Join order {oid} items with products:\n" + "\n".join(lines),
                f"Order {oid} has {len(items)} line item(s).",
            )
        )

    for oid in (101, 102, 103, 105, 106, 107, 109, 110, 113, 114, 115, 116):
        items = [it for it in ORDER_ITEMS if it[1] == oid]
        terms = []
        tot = 0
        for it in items:
            p = prod_by_id[it[2]]
            sub = it[3] * p[3]
            tot += sub
            terms.append(f"{p[1]} (${p[3]}) * {it[3]} = {sub}")
        specs.append(
            (
                f"nl_sft_join_rev_{oid}",
                f"What was the total dollar revenue (sum of qty * price) for order {oid}?",
                f"SELECT SUM(oi.qty * p.price) FROM order_items oi JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id = {oid};",
                f"Order {oid} revenue: " + " + ".join(terms) + f" = {tot}",
                f"Order {oid} generated ${tot} in total revenue.",
            )
        )

    for status in ("shipped", "paid"):
        matches = [o for o in ORDERS if o[2] == status]
        specs.append(
            (
                f"nl_sft_join_status_{status}",
                f"List all {status} orders along with the customer's name, returning order_id and customer name ordered by order_id.",
                f"SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = '{status}' ORDER BY o.order_id;",
                f"{status} orders with customers: "
                + ", ".join(f"({o[0]}, {cust_by_id[o[1]][1]})" for o in matches),
                f"Found {len(matches)} {status} orders.",
            )
        )

    for city in ("Denver", "Boston"):
        matches = [o for o in ORDERS if cust_by_id[o[1]][2] == city]
        specs.append(
            (
                f"nl_sft_join_city_{city.lower()}",
                f"Which orders were placed by customers in {city}? Return order_id and customer name ordered by order_id.",
                f"SELECT o.order_id, c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE c.city = '{city}' ORDER BY o.order_id;",
                f"Orders from {city}: "
                + ", ".join(f"({o[0]}, {cust_by_id[o[1]][1]})" for o in matches),
                f"{city} customers placed {len(matches)} orders.",
            )
        )

    tier_counts: dict[str, int] = {}
    for o in ORDERS:
        t = cust_by_id[o[1]][3]
        tier_counts[t] = tier_counts.get(t, 0) + 1
    specs.append(
        (
            "nl_sft_join_orders_tier",
            "How many orders were placed by each customer membership tier? Return tier and order count ordered by tier.",
            "SELECT c.tier, COUNT(o.order_id) FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.tier ORDER BY c.tier;",
            "Orders per tier: "
            + ", ".join(f"{t}={n}" for t, n in sorted(tier_counts.items())),
            "Counted orders grouped by membership tier.",
        )
    )

    conn = build_connection()
    examples: list[SFTExample] = []
    try:
        for tid, question, sql, think_body, summary in specs:
            clean_sql = sql.strip()
            if clean_sql in forbidden_sql:
                continue
            _, rows = run_query(clean_sql, conn=conn)
            resp = (
                f"<think>\nSQL plan: {clean_sql}\n{think_body.strip()}\n</think>\n"
                f"{summary.strip()}\n{format_gold_json(rows)}"
            )
            examples.append(
                SFTExample(
                    task_id=tid,
                    sql=clean_sql,
                    prompt=make_nl_prompt(question),
                    response=resp,
                )
            )
    finally:
        conn.close()
    return examples


def select_nl_tasks(
    tiers: Sequence[int] | None = None,
    tasks: Sequence[NLTask] = TRAIN_NL_TASKS,
) -> list[SQLTask]:
    if tiers is None:
        return [t.as_sql_task() for t in tasks]
    allowed = set(tiers)
    return [t.as_sql_task() for t in tasks if t.difficulty_tier in allowed]
