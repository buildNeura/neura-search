# Live probes

Security probes that run against a real, populated database the moment they are executed
(`python tests/live/probe_*.py`). They are not collected by pytest. They become ordinary
tests once the fresh-install schema exists (see docs/design/accounts-and-access.md and the
install guide); until then run them only against a disposable install.
