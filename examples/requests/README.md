# Sort requests with your own small AI

You can teach a small AI to sort what people ask for, such as "add toothpaste to my
shopping list". In our run it got 0 of 31 new requests right before the training and
26 after. It runs on your computer and a call costs nothing. Try it:

```sh
frugl app
```

It opens a page in your browser. These 254 requests in nine kinds are the first
example there. To sort your own texts give the page a CSV file with a text and its
kind in each row.

## Where the requests come from

`requests.jsonl` has the requests with their kinds. They are from
[MASSIVE 1.0](https://github.com/alexa/massive) by Amazon
and its text from [SLURP](https://github.com/pswietojanski/slurp), under
[CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md). They are
changed: `prepare.py` takes at most 40 of a kind from
[the cases of the assistant job](../../docs/jobs/assistant.json), leaves out the
details and gives nine groups of actions a shorter name.

They are test cases of that [job](../jobs). Test a model for that job only if it has
not learned these requests.
