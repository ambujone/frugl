# Requests

`requests.jsonl` has 254 requests to a home assistant and the kind of each, in
nine kinds. `frugl app` offers it as an example because its answers are right or
wrong.

The requests are from [MASSIVE 1.0](https://github.com/alexa/massive) by Amazon
and its text from [SLURP](https://github.com/pswietojanski/slurp), under
[CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md). They are
changed: `prepare.py` takes at most 40 of a kind from
[the cases of the assistant job](../../docs/jobs/assistant.json), leaves out the
details and gives nine groups of actions a shorter name.

They are test cases of that [job](../jobs), so a model that learned them cannot
take its test.
