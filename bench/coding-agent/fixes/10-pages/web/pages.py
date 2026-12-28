def page(items, number, size):
    if size < 1:
        raise ValueError(f"a page cannot have {size} items")
    pages = max(1, -(-len(items) // size))
    number = min(max(number, 1), pages)
    start = (number - 1) * size
    return {
        "items": items[start : start + size],
        "number": number,
        "pages": pages,
        "previous": number - 1 if number > 1 else None,
        "next": number + 1 if number < pages else None,
    }


def links(number, pages):
    near = range(max(1, number - 2), min(pages, number + 2) + 1)
    out, last = [], 0
    for n in sorted({1, pages, *near}):
        if n > last + 1:
            out.append(None)
        out.append(n)
        last = n
    return out
