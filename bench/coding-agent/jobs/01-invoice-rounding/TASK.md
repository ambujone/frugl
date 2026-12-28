The customers of our shop complain that some invoices are one cent off.

Amounts in `invoice/` are floats. Make every amount that the package returns a `decimal.Decimal` with two places. Round half a cent up (1.005 becomes 1.01 and 2.675 becomes 2.68). The tax is worked out and rounded for each line and the total is the sum of the rounded lines. Prices and rates may be given as strings, ints or floats, and a float means the number that Python prints for it.

Run the tests with `python3 -m unittest`.
