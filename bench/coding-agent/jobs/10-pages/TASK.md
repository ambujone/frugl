The list of tickets in our web app shows one page at a time. `web/pages.py` has bugs: the last page is missing when it is not full and an empty list has no page at all.

`page(items, number, size)` must return a dict with:
- `items`: the items of page `number`, counted from 1,
- `number` and `pages`: this page and how many there are. An empty list has 1 empty page.
- `previous` and `next`: the numbers of the pages next to it, or `None`.

A number below 1 gives the first page and one past the end the last page. A size below 1 raises `ValueError`.

Also write `links(number, pages)`, which returns what stands below the list: the first page, the last page and every page at most 2 away from `number`, in order, with `None` where one or more pages are left out. `links(6, 12)` is `[1, None, 4, 5, 6, 7, 8, None, 12]`.
