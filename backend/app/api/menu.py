from fastapi import APIRouter, HTTPException, Query

from app.services.menu_service import (
    get_all_menu_items,
    get_menu_categories,
    get_menu_item_by_id,
)

router = APIRouter()


@router.get("/")
def read_menu(
    category: str | None = Query(default=None),
    search: str | None = Query(default=None),
):
    items = get_all_menu_items(category=category, search=search)

    return {
        "total": len(items),
        "items": items,
    }


@router.get("/categories")
def read_categories():
    categories = get_menu_categories()

    return {
        "total": len(categories),
        "categories": categories,
    }


@router.get("/{item_id}")
def read_menu_item(item_id: str):
    item = get_menu_item_by_id(item_id)

    if item is None:
        raise HTTPException(
            status_code=404,
            detail="Menu item not found",
        )

    return item
