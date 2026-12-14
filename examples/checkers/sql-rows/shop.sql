-- A small shop. reward.py builds this database in memory for each query.
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER, quantity INTEGER, day TEXT);

INSERT INTO customers VALUES
  (1, 'Ann', 'Paris'),
  (2, 'Bob', 'London'),
  (3, 'Chen', 'Paris'),
  (4, 'Dara', 'Berlin'),
  (5, 'Eve', 'London');

INSERT INTO products VALUES
  (1, 'Pen', 1.5),
  (2, 'Notebook', 4.0),
  (3, 'Lamp', 25.0),
  (4, 'Chair', 80.0);

INSERT INTO orders VALUES
  (1, 1, 1, 10, '2026-11-02'),
  (2, 1, 3, 1, '2026-11-15'),
  (3, 2, 2, 3, '2026-11-20'),
  (4, 3, 4, 2, '2026-12-01'),
  (5, 4, 1, 5, '2026-12-03'),
  (6, 2, 4, 1, '2026-12-05'),
  (7, 3, 2, 2, '2026-12-08');
