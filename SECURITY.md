# Security

## Reporting a problem

Please report security problems privately, not in a public issue. Use
[Report a vulnerability](https://github.com/ambujone/frugl/security/advisories/new)
on the repository's Security tab. Include what you ran and what happened.
You will get a reply within a week.

Fixes go into the next patch release, which credits the reporter unless you
ask not to be named.

## What frugl runs

Most of frugl reads files and writes files. A few commands run other
programs or code that a model wrote:

- `frugl train` runs the command given in a program's `reward` clause on
  each reply and the one in its `agent` clause for each prompt.
- `frugl train --host` opens a port to your network until the one computer
  that has the code of the run has joined. All that the two send is
  encrypted.
- The C memory-safety example in `examples/memsafe` compiles and runs C
  code that a model wrote. Run it on a throwaway machine such as Kaggle, not
  on your own computer.
- `frugl serve` listens only on 127.0.0.1 and has no login. It refuses
  requests that a web page sends or that name another host. Don't put it
  behind a proxy that a network you don't trust can reach.

A way to make any of these do more than the documentation says is a
security problem worth reporting.
