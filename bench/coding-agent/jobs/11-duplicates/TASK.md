Customers often write the same ticket twice. Write `merge_duplicates(tickets)` in `desk/duplicates.py`.

Two tickets are the same if they have the same customer and the same subject. Compare subjects without upper and lower case, without spaces at the ends, with any run of spaces as one and without any number of `Re:`, `Fw:` or `Fwd:` at the start. They also have to be at most 48 hours apart from the ticket before them in the same group, so a new ticket after a longer pause starts a new group.

The result is a list of new `Ticket`s, one for each group, sorted by `created` and then `id`. It has the id, customer, subject and time of the earliest ticket of the group (the lower id if two came at the same time), the highest priority of the group and all tags without repeats in the order in which they first appear. Tickets in the input are in any order and must not change.
