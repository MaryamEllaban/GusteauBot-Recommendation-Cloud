import pandas as pd
from pathlib import Path

SOURCE = Path("datasets/raw/menu_catalog.csv")
DESTINATION = Path("datasets/processed/menu_metadata.csv")


def contains_any(name, terms):
    return any(term in name for term in terms)


def classify_item(name_en, name_ar):
    name = f"{name_en} {name_ar}".lower()

    result = {
        "cuisine": "unknown",
        "contains_meat": "unknown",
        "contains_poultry": "unknown",
        "contains_fish": "unknown",
        "contains_shellfish": "unknown",
    }

    meat_terms = [
        "beef", "steak", "veal", "kofta", "كفتة",
        "pepperoni", "bolognaise", "meat",
        "لحم", "لحمة",
    ]

    poultry_terms = [
        "chicken", "turkey", "duck", "دجاج",
        "فراخ", "شيش طاووق",
    ]

    fish_terms = [
        "fish", "tuna", "mullet", "bouri",
        "barbonya", "denac", "سمك", "بوري",
        "بلطي", "دنيس", "باربوني", "تونة",
    ]

    shellfish_terms = [
        "shrimp", "prawn", "calamari",
        "جمبري", "كاليماري",
    ]

    if contains_any(name, meat_terms):
        result["contains_meat"] = "yes"

    if contains_any(name, poultry_terms):
        result["contains_poultry"] = "yes"

    if contains_any(name, fish_terms):
        result["contains_fish"] = "yes"

    if contains_any(name, shellfish_terms):
        result["contains_shellfish"] = "yes"

    # Cuisine labels inferred from names only
    if "egyptian" in name or "om ali" in name:
        result["cuisine"] = "Egyptian"

    elif "oriental" in name or "lebanese" in name:
        result["cuisine"] = "Middle Eastern"

    elif "greek" in name:
        result["cuisine"] = "Greek"

    elif any(term in name for term in [
        "pizza", "napolitana", "carbonara",
        "alfredo", "lasagnia",
    ]):
        result["cuisine"] = "Italian-style"

    elif "mexican" in name:
        result["cuisine"] = "Mexican-style"

    return result


def main():
    menu = pd.read_csv(SOURCE, encoding="utf-8-sig")
    metadata = pd.read_csv(DESTINATION, encoding="utf-8-sig")

    if len(menu) != len(metadata):
        raise ValueError("Menu and metadata row counts do not match.")

    if menu["item_id"].tolist() != metadata["item_id"].tolist():
        raise ValueError("Menu item IDs do not match.")

    columns = [
        "cuisine",
        "contains_meat",
        "contains_poultry",
        "contains_fish",
        "contains_shellfish",
    ]

    for column in columns:
        if column not in metadata.columns:
            metadata[column] = "unknown"

    for index, row in menu.iterrows():
        result = classify_item(
            row["name_en"],
            row["name_ar"],
        )

        for column, value in result.items():
            metadata.loc[index, column] = value

    metadata["verification_status"] = "name_based_unverified"

    metadata.to_csv(
        DESTINATION,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Updated {len(metadata)} menu items.")

    print("\nIngredient indicators:")
    for column in columns[1:]:
        count = (metadata[column] == "yes").sum()
        print(f"{column}: {count}")

    print("\nCuisine distribution:")
    print(metadata["cuisine"].value_counts().to_string())

    print("\nAll classifications remain unverified.")


if __name__ == "__main__":
    main()
