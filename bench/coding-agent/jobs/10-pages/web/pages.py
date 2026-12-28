def page(items, number, size):
    pages = len(items) // size
    start = number * size - size
    return {
        "items": items[start : start + size],
        "number": number,
        "pages": pages,
        "previous": number - 1,
        "next": number + 1,
    }
