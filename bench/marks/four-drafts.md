# Marks for joining four drafts

Written on 2026-12-28 before the first test of the joined branch. The drafts
are boss-page (585), any-spreadsheet (586), mistakes-to-tests (597) and
past-decisions (600) on main at 7c6ebb22.

1. Every test that one of the four branches adds or changes is in the joined
   branch and passes. A test that had to change to fit another branch is named
   with the reason.
2. The full suite, with the ignored tests that touch the four drafts, has no
   failure that main does not have on the same machine.
3. `frugl app` leaves refused answers out of the training rows. A test shows
   it, which fails before the fix.
4. One run with the built program goes from start to end with commands that are
   in the docs only: open a table with accepted and refused answers in the app,
   train, score, make the page, correct three answers, train the next version
   and see which mistakes it fixed.

A missed mark ends the claim that the four can land together. No mark is about
speed. Times of this machine are not published.
