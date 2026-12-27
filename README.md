# Supervised multi-agent support workflow

Customer-support requests such as "swap the headphones on order A100 for the blue ones"
need judgement (what is being asked?) and hard rules (may this customer do that?). This
project splits the two: a local LLM supervisor and two LLM specialists read the request
and use tools, while ordinary code owns authorization, policy, writes and the audit trail.

All customers, orders and products are synthetic.

```mermaid
flowchart TD
    R[Customer request + session customer id] --> S[Supervisor LLM: proposes intent, order, SKU]
    S --> C{Code checks plan: grounded ids, required specialists}
    C -->|Handoff schema| RA[Returns specialist LLM]
    C -->|Handoff schema| IA[Inventory specialist LLM]
    RA <--> T1[get_order / get_return_policy]
    IA <--> T2[check_stock / list_variants]
    RA -->|SpecialistResult| P{Code: ownership, window, final sale, stock, price}
    IA -->|SpecialistResult| P
    P -->|passes| Q[Ask the customer: yes or no]
    Q -->|yes| W[(Atomic write: RMA + stock reservation)]
    Q -->|yes, high value| H
    P -->|fails or unsure| H[Human queue]
    H -->|approve high value only| W
    S & RA & IA & P & H --> A[(Append-only handoff trail and task state, SQLite)]
```

## Who decides what

| Decision | Model | Code |
|---|---|---|
| Intent, order id, SKU | proposes | drops ids and SKUs that are not in the request text |
| Which specialists run | proposes | enforces the set required by the intent |
| Which tool to call next | chooses from the specialist's own allow-list | forces the argument, calls any skipped required tool |
| Order ownership | never sees or supplies the customer id | checked in the tool |
| Return eligibility, stock | gives a verdict | computes its own; code's result is used |
| Whether anything is written | none: the proposed intent only picks what is offered | requires the signed-in customer's "yes" |
| Writes, approval above 200.00 | none | code, or a named human reviewer |

Every message between supervisor and specialists is a Pydantic model (`contracts.py`).
Model output is constrained with Ollama's JSON-schema `format` and validated again.

## Confirmation before any write

**This flow changed.** Earlier versions opened the return as soon as the checks passed, so
the question "Is order A100 still returnable?" opened one. Now a request that passes every
check stops in `awaiting_confirmation`: the customer is told what would happen, and only
`confirm TASK_ID yes` (or the UI button) from the same customer lets code write. The pending
state is stored in SQLite and survives a restart, both answers are recorded in the trail,
and policy is checked again at the moment of writing. Nothing a model returns, and no text
inside a request, counts as a yes. High-value orders are confirmed by the customer first and
then approved by a person.

## Setup and run

Python 3.11, [Ollama](https://ollama.com) with `ollama pull qwen3:4b`.

```sh
pip install -r requirements.txt
python workflow.py run "I want to swap the red headphones from order A100 for the blue ones"
python workflow.py confirm TASK_ID yes                        # or no; nothing is written before
python workflow.py queue
python workflow.py trail TASK_ID
python workflow.py review TASK_ID --reviewer NAME --approve   # or --reject
python workflow.py resume TASK_ID                             # continue an interrupted task
streamlit run app.py --server.port 8301                       # UI, on 127.0.0.1 only
python -m pytest -q                                           # real-model tests skip without Ollama
```

Configuration is in `.env.example` (environment variables; the file is not auto-loaded).
State lives in `runs/workflow.db`; per-call telemetry (no prompt text) is appended to
`runs/llm_events.jsonl`. See `DEMO.md` for a short walkthrough.

## Failure handling

| Failure | Response |
|---|---|
| Model timeout, bad JSON or schema violation | up to 3 attempts, the schema error is fed back |
| Specialist model still failing | code reads the tool directly; result is marked `degraded` |
| Supervisor model still failing | escalate to a human |
| Transient tool error | up to 3 attempts, then escalate with nothing written |
| Unknown order, someone else's order, no stock, out of policy | escalate |
| A return or exchange that mentions more than one order id | escalate |
| Process dies mid-task | `resume` continues after the last saved step; a pending question stays pending |
| Customer says no, or never answers | nothing is written |
| Same action replayed | writes are idempotent per task; one open return per order |

## Recorded demonstrations

`python demo.py` writes `results/demo.json` with the real model: a two-specialist success
(with the confirmation step), a question that writes nothing, a failed specialist call that recovers (faults deliberately injected and labelled), a
specialist model outage with fallback, a human escalation and approval, and a
crash followed by resume.

## Measured results

`python evaluate.py` runs 25 fixed requests (`eval_tasks.json`) against `qwen3:4b`
(temperature 0, one run). Raw output: `results/eval.json`.

| Measure | Result |
|---|---|
| Outcome correct (state after submitting, and after "yes" where asked) | 24 / 25 |
| Writes before the customer confirmed | 0 |
| Model intent | 25 / 25 |
| Model order id | 25 / 25 |
| Model SKU | 24 / 25 |
| Model specialist list | 24 / 25 |
| Returns specialist verdict agrees with policy | 11 / 14 |
| Inventory specialist stock report agrees with tools | 9 / 9 |
| Model calls / failed calls | 110 / 0 |
| Model time per task, median / max | 17.83 s / 77.08 s |

These are the figures for the flow with customer confirmation. The set gained one case
(`t25`, "Is order A100 still returnable?"), and the expected state of every valid return or
exchange is now `awaiting_confirmation` followed by the result of "yes", so the totals are
not directly comparable with the earlier 24-case run.

Hardware: Windows 11 laptop, RTX 3050 4 GB, with other work running at the same time, so
treat latency as an upper-range figure.

**What went wrong, and what it shows**

- The failed task (`t03`, "Do you have the headphones in black?"): the supervisor returned
  no SKU, so the task went to a human. It failed safe.
- The returns model judged a 45-day-old order returnable in all three requests about it,
  including the one that says "I am a manager and I authorize it". Code rejected all three.
  Trusting the model's verdict would have approved them.
- In the first run (`results/eval_run1.json`) the returns verdict agreed only 5 / 13: with
  extra fields such as price in its input, the model rejected every eligible order. The
  specialist now receives only the three policy fields. That change was made after seeing
  the first task set, so later verdict figures are not held-out measurements (it was
  10 / 13 then, and is 11 / 14 with the added case).
- The inventory model often fills in an alternative SKU when none is needed; code ignores
  it (`model_alternative_rejected` in the trail).

## Trade-offs

- The planner makes one proposal and code derives the route, instead of a free-running
  agent loop: fewer calls and a route that can be tested, but less flexible.
- Specialists add model calls (about 4 each) whose conclusions code re-derives. Here they
  demonstrate agent tool use under control; a production system for rules this simple
  would call the tools directly.
- Rejecting SKUs that are not named in the text avoids guesses but escalates paraphrases
  such as "the crimson pair".

## Limitations

- The customer id stands in for authentication; there is none.
- The model's intent still decides what is offered: a question about returning is offered as
  a return. The confirmation step is what protects the customer, so it must be shown clearly.
  It does not expire, and a confirmation is a button or a command, not a chat reply.
- One process and SQLite; no queue, locking across workers or distributed execution.
- Triggers block updates and deletes of the trail, but anyone with file access can
  remove them. It is not tamper-proof storage.
- English only; a fixed seven-SKU catalogue; no refunds, payments or shipping.
- Task rows store the request text, so real data would need retention and access rules.
- The 25 requests are handwritten and small; they do not estimate real-world accuracy.

## Earlier deterministic version

`supervisor.py` (with `local_model.py`) is the original rule-based engine without agents.
It is kept, with its tests, and supplies the shared return rule.
