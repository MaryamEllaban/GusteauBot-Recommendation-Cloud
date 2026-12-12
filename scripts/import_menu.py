import csv
import os
import re
from decimal import Decimal

import psycopg


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "datasets/raw/menu_catalog.csv")
ENV_PATH = os.path.join(BASE_DIR, ".env")


def read_db_password():
    with open(ENV_PATH, encoding="utf-8") as env_file:
        for line in env_file:
            line = line.strip()
            if line.startswith("POSTGRES_PASSWORD="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")

    raise RuntimeError("POSTGRES_PASSWORD was not found in .env")


def parse_price(price):
    numbers = re.findall(r"\d+(?:\.\d+)?", str(price))

    if not numbers:
        raise ValueError(f"Cannot parse price: {price}")

    values = [Decimal(number) for number in numbers]

    if len(values) == 1:
        return values[0], values[0]

    return min(values), max(values)


def main():
    password = read_db_password()

    with open(CSV_PATH, newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = []

        for item in reader:
            price = item["price_egp"].strip()
            price_min, price_max = parse_price(price)

            source_page = item["source_page"].strip()

            rows.append((
                item["item_id"].strip(),
                item["name_en"].strip(),
                item["name_ar"].strip() or None,
                item["category"].strip(),
                price,
                price_min,
                price_max,
                item["description"].strip() or None,
                int(source_page) if source_page else None,
                item["notes"].strip() or None,
            ))

    query = """
        INSERT INTO menu_items (
            item_id, name_en, name_ar, category,
            price_egp, price_min_egp, price_max_egp,
            description, source_page, notes
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (item_id) DO UPDATE SET
            name_en = EXCLUDED.name_en,
            name_ar = EXCLUDED.name_ar,
            category = EXCLUDED.category,
            price_egp = EXCLUDED.price_egp,
            price_min_egp = EXCLUDED.price_min_egp,
            price_max_egp = EXCLUDED.price_max_egp,
            description = EXCLUDED.description,
            source_page = EXCLUDED.source_page,
            notes = EXCLUDED.notes;
    """

    with psycopg.connect(
        host="127.0.0.1",
        port=5433,
        dbname="gusteau_db",
        user="gusteau_user",
        password=password,
    ) as connection:
        with connection.cursor() as cursor:
            cursor.executemany(query, rows)

            cursor.execute("SELECT COUNT(*) FROM menu_items;")
            total = cursor.fetchone()[0]

    print(f"Successfully imported {len(rows)} menu items.")
    print(f"Total items in database: {total}")


if __name__ == "__main__":
    main()
