# Marks: coding agents on `frugl serve`

Written on December 27, 2026, before the first measurement.

The claim: coding agents and apps work with a local model on frugl as they do
with a cloud API. "Point your coding agent at your own computer. Change one
line, pay for no call."

What is judged is the protocol and not the answer of the model.

## The kill test

Real clients ask `frugl serve` with a small model: the SDKs of OpenAI and
Anthropic for Python and JavaScript and at least four open-source coding agents
or agent frameworks that install without an account. If nothing breaks, the work
stops and the table of what was tried is the result.

A protocol fault is one of these:

- the client raises an error or retries because of the form of a reply
- a tool call is lost, comes as text, or does not fit the schema of its tool
- a stream ends without its end event, its stop reason or its token counts
- a request that the client sends by default is refused
- a prompt longer than the context gives an answer, or an error that the client
  does not take for a full context where it knows such an error

## The marks

| Mark | Passed if |
|---|---|
| Ten tool calls | each client finishes a scripted task of ten tool calls 20 of 20 times without a protocol fault |
| Prompt cache | in the second request of a session with a 10,000 token prompt no token of the unchanged prompt is computed twice, counted in tokens |
| Schema | every tool call of the runs above fits the schema of its tool, checked by a validator that is not part of frugl |
| One line | one page has one line to copy for each client |
| Proof | a test in the repo replays the requests of each client without a network |

A mark that is missed ends the claim. It is not measured again with other
settings.
