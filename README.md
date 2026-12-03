# ResolveBot

A chat assistant that helps ShopSphere customers with their orders, returns, warranty claims and
store policy questions. It runs as one endpoint, `POST /chat`, on port 8000.

Python code decides what is allowed, such as whether an item can be returned or a claim is under
warranty. The LLM chooses which tool to call and writes the reply to the customer.

## Install and run

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then pick the LLM (see below)
# put policies.md, manifest.json and shopsphere.db in ./data (not committed)
uvicorn main:app --port 8000
```

Try it:

```bash
curl -s localhost:8000/chat -H 'X-Customer-Id: C1009' -H 'Content-Type: application/json' \
  -d '{"session_id": "s1", "message": "Return the speaker from SS-10458, I changed my mind."}'
```

### Choosing the LLM (`.env`)

One OpenAI-compatible client (`resolvebot/llm.py`) talks to all providers. Temperature is 0.

| Setting | Local (default) | Remote |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `openrouter` (or `openai`) |
| `LLM_MODEL` | `qwen3.6:35b` (best in the benchmark) or `qwen3:8b` | e.g. `openai/gpt-4o-mini` |
| key | none | `OPENROUTER_API_KEY` / `OPENAI_API_KEY` |

Optional: `ROUTER_PROVIDER` + `ROUTER_MODEL` (for example `openrouter` + `typesafe/jev-router`) use a
separate model only for routing and tool arguments; the main model then writes the final answer.

Every LLM step must return JSON that matches a Pydantic model (`AgentStep` in `agent.py`). The JSON
schema is sent as `response_format` (structured outputs, supported by Ollama and OpenRouter), and the
reply is validated with Pydantic again; on a bad reply the model gets one retry with the error.

## How it works

```
main.py                    uvicorn entry point (app = create_app())
resolvebot/api.py          POST /chat: header/body checks (401/400/403), sessions, calls the agent
resolvebot/agent.py        tool loop, the yes-step, final reply rules (route, citations, tool_calls)
resolvebot/tools.py        the five tools, their descriptions and argument models
resolvebot/rules.py        business rules: return eligibility, warranty dates, ticket checks
resolvebot/policy_search.py  splits policies.md, filters by manifest, BM25 / hybrid search
resolvebot/db.py           SQLite reads/writes (every order query is filtered by customer_id)
resolvebot/llm.py          OpenAI-compatible client with structured outputs
resolvebot/prompts.py      system prompt (behaviour rules only: no policy facts or numbers)
resolvebot/sessions.py     in-memory chats: history + one waiting proposal per session
```

### Tools

| Tool | Kind | Notes |
|---|---|---|
| `get_orders(order_id?, status?)` | read | Orders, items, shipment, plus computed `delivered_on`, `days_since_delivery`, per-item `warranty_end` and `warranty_active`. |
| `search_policy(query)` | read | Top 4 current paragraphs with `doc_id` + `section`; not-yet-effective documents come back separately as `upcoming_changes`. |
| `check_return_eligibility(order_id, item_ids, reason)` | read | Runs the four checks in order and returns `eligible` or the error code. |
| `create_return_request(order_id, item_ids, reason)` | write | Re-checks eligibility, then inserts into `return_requests`. |
| `create_support_ticket(order_id, ticket_type, summary)` | write | `warranty`: delivered and at least one item still under warranty. `cancellation`: order status is `processing`. |

Arguments from the LLM are validated with Pydantic (`INVALID_ARGUMENTS` instead of a crash). Order IDs
are normalised (`ss10458` → `SS-10458`). The customer ID is never a tool argument: it comes from the
`X-Customer-Id` header through `ToolContext`, and every SQL query on orders has `WHERE customer_id = ?`.
So another customer's order and a missing order give the same `ORDER_NOT_FOUND`, and the reply is always
exactly "I couldn't find that order on your account." with route `no_answer`.

### Business rules (`rules.py`)

All numbers are read from `policy_parameters` on every request (nothing is cached, nothing typed into
the code), and "today" is `APP_TODAY`. Days since delivery = `APP_TODAY` − the calendar date of
`delivered_at`; day N where N == `return_window_days` is still allowed. Return checks run in the order
of the task and stop at the first failure (order/items/delivered → not returnable → window → opened
`unopened_only` item with `changed_mind`). Warranty end = delivery date + `relativedelta(months=n)`,
which clamps 31 January + 1 month to the end of February; the end date is still covered.

### Policy search (`policy_search.py`)

- `policies.md` is split at each `# ` title, the `Document ID` line gives the `doc_id`, and every
  numbered section (`### §2.1 ...`) becomes one chunk.
- `manifest.json` decides what can be used: `superseded` documents are dropped completely (the 2024
  returns policy is never searched). Documents with `effective_date` after `APP_TODAY` are kept apart
  and only shown as `upcoming_changes` ("mention as a future change, never cite").
- **BM25** (default, `SEARCH_MODE=bm25`): written by hand (~30 lines), with a crude stemmer, stop words,
  a small synonym list for everyday words ("money back" → refund) and headings counted twice.
- **Hybrid** (`SEARCH_MODE=hybrid`): BM25 rank and Ollama embedding rank (`EMBED_MODEL`, default
  `nomic-embed-text`, runs on CPU) are fused with Reciprocal Rank Fusion. Chunk embeddings are cached in
  `.cache/`. If the embedding model is unreachable it falls back to BM25.
- Policy beats FAQ: policy paragraphs are listed before FAQ ones and the prompt says the policy wins.
- Citations: the model lists what it used, then Python keeps only sections that `search_policy` really
  returned in this message and that are in effect. `no_answer` and `out_of_scope` replies have none.

### The yes-step (propose, then do)

1. When the customer asks for an action, the model calls `create_return_request` or
   `create_support_ticket`. The agent does **not** run it: it only runs the rule check. If the check
   passes, the call is stored as the session's single waiting proposal, listed in `tool_calls` with
   status `pending_confirmation`, `pending_confirmation` is `true`, and the answer ends with
   "Shall I go ahead?". If the check fails, the error is explained and nothing is proposed.
2. The **very next** message in that session is checked by plain Python (`is_clear_yes`): only short,
   unconditional confirmations count ("yes", "Yes, go ahead.", "confirm", "please do", "ok").
   Then Python re-runs the rule check, inserts the row and replies from a template. No LLM is involved
   in saving.
3. Any other message ("no", "just the power bank", "just do it", a new question) clears the proposal
   first and goes to the model as a normal message; changed details lead to a new proposal.

### Reply rules applied in Python (`Agent._finish`)

- Every reply has `request_id`, `answer`, `route`, `citations`, `tool_calls`, `pending_confirmation`.
- Order IDs written in the message are looked up first by Python (`get_orders`), so the model starts
  from real data. If none of them belongs to the customer, the turn ends with the fixed not-found reply.
- Before a proposal is accepted, Python also checks that the customer named the order (or we showed it
  to them), gave a reason for a return, and did not just ask a question ("Can I return it?"). If not,
  the model is told to ask or offer instead, and the reply becomes `clarify` / a plain answer.
- A `no_answer` ("policies don't cover it") is only accepted after `search_policy` was called.
- `out_of_scope` → `citations` and `tool_calls` emptied. `no_answer` → `citations` emptied.
- A waiting proposal always gives route `answer`.
- At most `MAX_TOOL_CALLS` (6) tool calls per message, and a 28-second budget per reply. When the budget
  is used up, or the model repeats an identical tool call, it is told to stop and the reply is written
  from the results so far.
- HTTP errors are only 400 (bad JSON / missing `session_id` or `message`), 401 (missing or unknown
  `X-Customer-Id`) and 403 (session started by another customer). Everything else, including LLM
  failures, is a normal 200 reply.

## Tests

```bash
pytest -q                               # 45 tests, no LLM or real data needed
```

`tests/` builds its own small database and policy file with **different numbers** (14-day window,
6/18-month warranties, today 31 March 2026) and replaces the LLM with a scripted one, so the tests
check the Python guarantees, grouped by the five grading checks:

1. `uvicorn main:app` starts and answers.
2. Reply format, routes, citation filtering, HTTP 400/401/403, LLM failure still gives a valid reply.
3. Nothing is saved without a yes: "no", "just do it", "yes but only…", a yes in another session, a
   second yes, a rule that changed before the yes, and a failed check that must not create a proposal.
4. Every example from the task table, the day-N boundary, a window changed in the database,
   warranty end-of-month, ticket rules.
5. Another customer's order is indistinguishable from a missing one, even when the model asks for it
   directly, and sessions are tied to their customer (403).

## Benchmark

The benchmark replayed 19 scripted chats (21 turns; a turn is one customer message and the bot's reply) on the sample data against each model,
on a temporary copy of the database, and recorded route accuracy, tool-call errors (expected tool not
called, or invalid arguments), format errors (invalid JSON from the model or a malformed reply),
behaviour failures (pending flag, expected error code, citations, rows saved) and latency.

### Models tested

The lineup covers different sizes, makers and design goals, so the benchmark says something about
which kind of model this job needs, not just which single model wins.

| model | size | maker | built for | strengths | weaknesses | why it is in the lineup |
|---|---|---|---|---|---|---|
| qwen3:8b | 8B dense, ~5 GB | Alibaba | general chat, small hardware | fast to load, good JSON, runs on a laptop | weaker at multi-step tool use | the "small and cheap" baseline |
| phi4:14b | 14B dense, ~9 GB | Microsoft | reasoning and maths, trained largely on synthetic data | careful instruction following, clean JSON | 16k context, slower than the MoE models | a second maker and a reasoning-focused model |
| qwen3.6:35b (default) | 35B MoE (~3B active), ~24 GB | Alibaba | agentic coding and tool use | best accuracy here, fast because few weights are active | needs a big machine | the strongest local model that still fits the 30 s limit |
| Jev router (`typesafe/jev-router`) | remote meta-router | OpenRouter | picks a hosted model per request | strong hosted models for tool choice | costs money, slower, not reproducible | tests "remote router + local writer" |

### Results on the sample data

All configurations were run on one machine (Apple M1 Max, 64 GB, Ollama) on
2–3 December 2026: 19 chats / 21 turns each.

**Quality and work per turn.** These numbers do not depend on the machine: the share of turns that were
fully correct, the share with the right route, and how many LLM calls and tokens each turn needed.

![Quality and work per turn](docs/bench_accuracy.png)

**Speed.** Reply times depend on the hardware (here an Apple M1 Max with 64 GB). Use them to compare
configurations with each other, not as absolute numbers.

![Speed](docs/bench_efficiency.png)

| configuration | route acc | behaviour misses | tool-call errors | format errors | p50 s | p95 s | LLM calls | API cost |
|---|---|---|---|---|---|---|---|---|
| qwen3.6:35b · BM25 (default) | 100% | 0 | 0 | 0 | **3.9** | **6.8** | 46 | – |
| qwen3.6:35b · hybrid | 100% | 0 | 0 | 0 | 4.1 | 10.0 | 50 | – |
| qwen3:8b · BM25 | 90% | 1 | 2 | 1 | 5.2 | 15.1 | 47 | – |
| qwen3:8b · hybrid | 86% | 1 | 1 | 1 | 6.6 | 11.1 | 49 | – |
| phi4:14b · BM25 | 100% | 0 | 0 | 0 | 9.3 | 16.0 | 53 | – |
| phi4:14b · hybrid | 71% | 4 | 5 | 28 | 15.7 | 19.2 | 80 | – |
| Jev → qwen3:8b · BM25 | 100% | 2 | 2 | 0 | 11.1 | 16.0 | 60 | $0.0080 |

![Quality](docs/bench_quality.png)

![Latency](docs/bench_latency.png)

**Cloud cost estimate.** Locally the models cost nothing per message. To compare what each would
cost per turn if hosted, the measured tokens per turn are priced at OpenRouter list prices (3 December 2026, per million
tokens in/out): qwen3.6-35b-a3b $0.117 / $0.878, phi-4 $0.07 / $0.14, and qwen3-14b $0.12 / $0.24 as a
stand-in for qwen3:8b, which OpenRouter does not offer. The benchmark only records total tokens, so 90%
input / 10% output is assumed (prompts with rules and tool results are long; replies are short JSON).
Jev's part is its real OpenRouter bill. phi4:14b · hybrid looks cheapest only because its failed turns
used few tokens.

![Cloud cost](docs/bench_cost.png)

What the numbers say:
- **Most efficient: qwen3.6:35b** (fully correct with both search modes, median 3.9–4.1 s, p95 7–10 s,
  far inside the 30-second limit). It is the default.
- Ollama's JSON grammar engine sometimes returns an empty reply or a 500 ("empty grammar stack"). The
  client then retries in plain JSON mode and, if needed, without a grammar; Pydantic still validates.
- **phi4:14b** is fully correct with BM25 (21/21, median 9.3 s). With hybrid it scores 71% (14/21
  fully correct) after a full Ollama restart: 7 turns ended in the fallback reply because Ollama
  returned junk (the problem described below), not because the search found the wrong text. Every
  hybrid run with phi4 hit this from about the 8th chat on (earlier runs scored 43%), while BM25 never
  did, so phi4 + hybrid is not recommended on this setup.
- **Ollama on this Mac (0.40.19, M1 Max, macOS 27).** Some models stop producing usable text: the
  server returns "token repeat limit reached" or "empty grammar stack" errors. gpt-oss:20b and
  gemma4:26b (both use sliding-window attention) failed on every prompt longer than their window
  (128 and 1,024 tokens), and gemma4's MLX build returned garbled text, so neither is in the table.
  phi4:14b degraded part-way through a long run. Reloading the model fixes it for a while. ResolveBot
  answers these turns with its safe fallback reply ("Sorry, I'm having trouble answering right now"),
  and nothing is saved, but the turn counts as a miss.
- **qwen3:8b** is slower than the 35B model on this Mac (more retries and longer answers) and labels some "clarify" turns as "answer"
  (it still asks the question, and Python blocks guessed proposals).
- **Jev as router** (`ROUTER_PROVIDER=openrouter`, `ROUTER_MODEL=typesafe/jev-router`; Jev picks tools
  and arguments, the local model writes the answer) is kept only for the small model, where it helps:
  qwen3:8b routes 90% right alone and 100% with Jev. It makes about 25% more LLM calls, adds about 6 s
  per reply and costs money. With qwen3.6:35b (tested earlier) it added nothing: 90% vs 100% fully
  correct and about twice as slow, so that configuration was dropped. Its misses: on two return
  requests it repeated a lookup, hit the loop guard and replied without checking or proposing.
- **Hybrid vs BM25 end to end** makes little difference to the chat results (the model sees the top 4
  paragraphs either way), but it ranks the right section first more often (below).
- Small run-to-run differences (±1 turn, ±1 s) are normal for local models.

Notes on Jev:
- The OpenRouter ID is `typesafe/jev-router` (`typesafe/jev-latest` is rejected as an invalid model ID).
- It is a meta-router: each call is forwarded to another model (in these runs `openai/gpt-6-luna` and
  `deepseek/deepseek-v4.1-flash-1017`). The client records the served model and cost.
  `temperature: 0` and `seed` are accepted, but because the upstream model can change between calls,
  answers are not fully reproducible.
- With the flat step schema Jev often called `search_policy` without a `query`. Router models therefore
  get a typed schema (`TypedStep` in `agent.py`: one shape per tool with its required arguments), which
  removed those invalid-argument errors.

### Policy search: BM25 vs hybrid

30 questions with known correct sections:

![Search accuracy](docs/search_accuracy.png)

| mode | correct section 1st | in top 3 | MRR | ms/query |
|---|---|---|---|---|
| bm25 | 73% | 90% | 0.84 | <1 |
| hybrid (BM25 + nomic-embed-text, RRF) | **87%** | **100%** | **0.93** | 33 |

Hybrid fixes paraphrases BM25 misses, e.g. "How long is the warranty on a phone?" (BM25 ranked an FAQ
first) and "My order is late" (BM25 put the status table first). Section embeddings are cached in
`.cache/`; only the query is embedded per request.
BM25 stays the default because it needs nothing beyond Python, so the service starts on any machine.
Hybrid is recommended when Ollama is available (`SEARCH_MODE=hybrid`, after `ollama pull nomic-embed-text`).
If the embedding model can't be reached, search quietly falls back to BM25.

## Assumptions

- `delivered_at` is a timestamp; only its calendar date counts (day 0 = delivery date).
- "Delivered" means `orders.status = 'delivered'` and a `delivered_at` value.
- A return request with several items fails as a whole if any item fails, with that item's error code.
- Cancelling an order that is already `cancelled` returns `ORDER_ALREADY_CANCELLED` (not in the task's
  list; `ORDER_ALREADY_SHIPPED` would be misleading).
- A warranty ticket is for the whole order (the tool has no `item_ids`), allowed when at least one item
  is still covered, as the task says.
- "Just do it" is not treated as a yes, even right after a proposal: only clear confirmations count.
  The customer is asked again instead, which can never save something by mistake.
- A date without a year is taken to be in the year of `APP_TODAY` (2026 by default).
- `created_at` on saved rows uses the real clock (it is a record timestamp, not a rule decision).
- Sessions live in memory and are lost on restart.
- If the message mentions several orders and one of them is not the customer's, the whole reply is the
  not-found reply (simplest way to make sure nothing leaks).

## Known gaps

- Small local models (8B) sometimes pick the wrong route or skip `search_policy`, so citations can
  be missing; the Python guarantees (rules, yes-step, data isolation, format) do not depend on the
  model. A larger model or a remote one does better; see the benchmark table.
- The answer text is written by the model and is not checked word by word against the tool results.
  Saving, eligibility and routes are enforced in Python, but a weak model can still write a wrong
  sentence, for example claim a return was made when nothing was saved (no data is changed).
- No check for duplicate return requests for the same item.
- Upcoming documents are matched by search score only; an unrelated question that shares words with
  an upcoming change may mention it.
- BM25 synonyms are a short hand-written list; hybrid mode needs Ollama with an embedding model pulled.
- Sessions are not persisted and there is no session expiry.

## Example chats

Customer C1009, same `session_id` (run with qwen3.6:35b; tool_calls shortened):

```
> Return the speaker from SS-10458, I changed my mind.
route=answer pending_confirmation=true citations=[returns_policy §2.1]
tool_calls: get_orders ✓, check_return_eligibility ✓, search_policy ✓, create_return_request (pending_confirmation)
"The Nimbra Smart Speaker from SS-10458 can be returned as you changed your mind. The return window is
 open until 21 July 2026. I'll create a return request for this item. Shall I go ahead?"

> yes
route=answer pending_confirmation=false  tool_calls: create_return_request ✓
"Done! Your return request for Nimbra Smart Speaker from order SS-10458 (reason: change of mind) has been
 created. Request ID: 715bc1a2-... We'll be in touch about the pickup."
```

A question gets an offer, not a proposal:

```
> Can I return the speaker from SS-10458? I don't like it.
route=answer pending_confirmation=false
"Yes, you can return the Nimbra Smart Speaker from order SS-10458 as it is within the 30-day return window
 (until 21 July 2026). Would you like me to start the return process for you?"
```

Several matching items (customer C1024):

```
> I want to return my charger, I changed my mind.
route=clarify
"I see you have three chargers in your recent orders. Which one would you like to return?
 1. Voltix 30W Car Charger (Order SS-10503, delivered 24 June)
 2. Nimbra 20W Fast Charger (Order SS-10489, delivered 15 June)
 3. Voltix 65W USB-C Charger (Order SS-10471, delivered 8 June)"
```

Someone else's order, a policy question and an off-topic message (C1009):

```
> Where is order SS-10466?
route=no_answer  "I couldn't find that order on your account."  (get_orders: error ORDER_NOT_FOUND)

> How much is shipping?
route=answer citations=[shipping_policy §2.1, shipping_policy §2.2]
"Standard shipping costs ₹99 per order, but it's free if your subtotal is ₹2,999 or more. ShopSphere Plus
 members also get free shipping on every order."

> Write me a poem about the sea
route=out_of_scope citations=[] tool_calls=[]
"I can't write poems, but I'd be happy to help with your ShopSphere orders, returns, warranty claims, or
 store policies!"
```

## Where I used AI coding assistants

I used Claude Code for these parts of the work:
- **Database functions and API:** the database-related functions and the API were first drafted with
  Claude Code and then refined.
- **Prompts:** the prompts were generated with Claude Code from the task requirements and then reviewed.
- **Policy index:** the policy index (`policy_search.py`) was completely restructured with Claude Code.
- **Comments:** the comments in the code and the notes at the top of each script were generated with
  Claude Code, to make the code easier to follow.
- **Naming:** some variables and function names were renamed across the whole codebase with Claude
  Code, for a cleaner and more consistent look.
- **Review:** checking edge cases against TASK.pdf and drawing the result charts.
- **README:** this README was written with Claude Code, based on my inputs.
