# Security policy

Backtest Auditor executes strategy code in a sandboxed subprocess (restricted builtins, an import allow-list,
sockets disabled, CPU, memory, file and fork limits). The sandbox reduces risk but is not a security boundary
for hostile code: audit code you are willing to run on the machine.

## Reporting a vulnerability

Please do not open a public issue for a sandbox escape or any other vulnerability. Use GitHub's private
"Report a vulnerability" button on the Security tab of this repository. I aim to reply within 7 days.

## Supported versions

Only the latest release receives fixes.
