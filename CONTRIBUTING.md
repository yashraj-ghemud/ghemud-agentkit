# Contributing to Ghemud AgentKit

Thanks for helping build a safer tool runtime for agents. Ghemud AgentKit was created and is maintained by **Yashraj Sachin Ghemud**.

## Setup

```bash
git clone https://github.com/yashraj-ghemud/ghemud-agentkit.git && cd ghemud-agentkit
pip install -e ".[dev]"
make test
```

## Ground rules

1. **The pipeline is the product.** Features that bypass validation, policy,
   or audit are not features — they're vulnerabilities. Every PR that adds a
   capability must state its security boundary in the PR description.
2. **Tests first for security behavior.** New guard? Negative test. New tool
   declaration? Validation test. New event? Assert it carries the stable
   invocation ID.
3. **Model output is untrusted.** Any code path that consumes model-produced
   fields must validate first. `tests/security/` is the pattern book.
4. **No secrets in telemetry, ever.** Events/audit/results pass through the
   redaction pipeline at emission time. There is no opt-out, and PRs adding
   one will be closed.
5. **Optional dependencies stay optional.** Core imports must never require
   extras; guard imports and raise `InteroperabilityError` with install
   instructions.
6. **Zero required dependencies in core.** Adding one requires a design
   doc explaining why wrapping/integrating is insufficient.

## Checklist

- [ ] `make lint && make typecheck && make test && make security`
- [ ] Docstrings on all public APIs (type hints are mandatory)
- [ ] `CHANGELOG.md` entry
- [ ] Docs updated if behavior changed
