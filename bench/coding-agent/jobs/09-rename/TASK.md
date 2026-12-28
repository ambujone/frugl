In the package `shop` the function `calc` in `shop/price.py` has a poor name and takes its arguments in a confusing order.

- Rename it to `net_price` and change its signature to `net_price(price, count, *, discount=0)`. Today it is `calc(count, price, discount)`.
- Change every caller in the repo so that all results stay the same.
- No `calc` may be left in the code, also not as an alias.
- A discount below 0 or above 100 raises `ValueError`.
