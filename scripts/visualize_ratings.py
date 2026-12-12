
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


DATA_DIR = Path("datasets/processed")
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# GusteauBot visual identity
BACKGROUND = "#120d0a"
SURFACE = "#1c1612"
TEXT = "#f4ebdd"
MUTED = "#b9a99a"
ACCENT = "#f2a33a"
GREEN = "#3fa66a"


def apply_style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)

    for spine in ax.spines.values():
        spine.set_color(MUTED)


def save_figure(fig, filename):
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=150,
        bbox_inches="tight",
        facecolor=BACKGROUND,
    )
    plt.close(fig)
    print(f"Saved: {OUTPUT_DIR / filename}")


def main():
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    distribution = pd.read_csv(
        DATA_DIR / "rating_distribution.csv"
    )
    user_stats = pd.read_csv(
        DATA_DIR / "user_rating_counts.csv"
    )
    item_stats = pd.read_csv(
        DATA_DIR / "item_rating_counts.csv"
    )

    # 1. Rating distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(BACKGROUND)

    bars = ax.bar(
        distribution["rating"].astype(str),
        distribution["count"],
        color=ACCENT,
        width=0.65,
    )

    ax.set_title("Rating Distribution", fontsize=16, pad=15)
    ax.set_xlabel("Rating (1-5)")
    ax.set_ylabel("Number of Ratings")
    apply_style(ax)

    ax.bar_label(bars, color=TEXT, padding=4)
    ax.grid(axis="y", alpha=0.15)

    save_figure(fig, "rating_distribution.png")

    # 2. User activity distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(BACKGROUND)

    ax.hist(
        user_stats["rating_count"],
        bins=range(
            int(user_stats["rating_count"].min()),
            int(user_stats["rating_count"].max()) + 2,
        ),
        color=GREEN,
        edgecolor=BACKGROUND,
        align="left",
    )

    ax.set_title("User Activity Distribution", fontsize=16, pad=15)
    ax.set_xlabel("Number of Ratings per User")
    ax.set_ylabel("Number of Users")
    apply_style(ax)
    ax.grid(axis="y", alpha=0.15)

    save_figure(fig, "user_activity_distribution.png")

    # 3. Item popularity distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(BACKGROUND)

    ax.hist(
        item_stats["rating_count"],
        bins=15,
        color=ACCENT,
        edgecolor=BACKGROUND,
    )

    ax.set_title("Item Popularity Distribution", fontsize=16, pad=15)
    ax.set_xlabel("Number of Ratings per Item")
    ax.set_ylabel("Number of Items")
    apply_style(ax)
    ax.grid(axis="y", alpha=0.15)

    save_figure(fig, "item_popularity_distribution.png")

    # 4. User-item matrix heatmap
    matrix = pd.read_csv(
        DATA_DIR / "user_item_matrix.csv",
        index_col="user_id",
    )

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor(BACKGROUND)

    image = ax.imshow(
        matrix.values,
        aspect="auto",
        interpolation="nearest",
        cmap="YlOrBr",
        vmin=1,
        vmax=5,
    )

    ax.set_title("User-Item Rating Matrix", fontsize=16, pad=15)
    ax.set_xlabel("Menu Items")
    ax.set_ylabel("Users")
    apply_style(ax)

    fig.colorbar(image, ax=ax, label="Rating")
    save_figure(fig, "user_item_matrix_heatmap.png")

    print("\nAll visualizations generated successfully.")


if __name__ == "__main__":
    main()
