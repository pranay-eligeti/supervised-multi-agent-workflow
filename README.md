# Supervised multi-agent workflow

A compact local support-workflow engine: the supervisor delegates to two distinct tool-backed specialists (returns policy and inventory), persists scoped order memory and records handoff start/completion/failure plus human-review queue events. Uses only fictional support data. Offline decisions are deterministic, not LLM reasoning. Optional local LLM produces an explanatory note, never changes a tool decision.

```mermaid
flowchart LR
 Request --> Supervisor
 Supervisor --> Returns[Returns specialist]
 Supervisor --> Stock[Inventory specialist]
 Returns --> Supervisor
 Stock --> Supervisor
 Supervisor --> Memory[SQLite scoped memory]
 Supervisor --> Audit[Handoff audit log]
 Supervisor --> Review[Human review queue]
```

## Run

```sh
python -B -m unittest discover -v
python supervisor.py demo
python supervisor.py --scope alice request exchange --order A100 --sku BLUE
python supervisor.py --scope alice audit
python supervisor.py --scope alice queue
```

The demo shows successful delegation to two specialists, unknown-SKU failure, policy escalation, reopening the DB and scoped memory isolation. It does not perform real refunds, stock reservations or external actions.

Optional real local model: add `--endpoint http://127.0.0.1:11434/v1/chat/completions --model YOUR_INSTALLED_MODEL` before the command. It must be a numeric-loopback OpenAI-compatible endpoint; local model availability was not verified. Transport tests use mocks.

## Evidence and interview

15 tests passed on Windows Python 3.14.6. See actual console transcript in `EVIDENCE.txt`. The demo's 30-second story: make a successful exchange request, then trigger an unknown SKU, show the failed handoff and human queue, and show why another scope cannot reuse the previous order.

Cost: $0 external API calls in offline mode; compute/electricity not measured. Limitations: single-process, rule-based dispatch and synthetic tools, no distributed task workers, real identity authorization or production audit immutability.
