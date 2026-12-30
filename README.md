# Grace

> **Experimental alpha** · Python 3.12+ · SQLite · Pydantic · [MIT](LICENSE)
>
> Grace learns from finite examples. A passing program can still be wrong.
> Use independent labels, keep a way to correct mistakes, and test before relying on it.

Grace turns a prompt into a callable Python function. You describe the task,
name its parameters and define the result. An LLM handles unfamiliar inputs.
Grace searches for a small deterministic program that explains the examples,
checks it on separate verified cases, then serves matching requests locally.

The caller keeps using the same function. When the input changes, Grace can
learn a second program. When a program fails, Grace can fall back to the LLM
and learn a replacement. All learned operations come from a [bounded language](docs/promotion.md#the-language).
Grace never executes model-generated source.

[Try it](#try-it-offline) · [Prompt API](#start-with-a-prompt) · [Recovery](#what-happens-when-something-changes) · [Token study](#how-many-tokens-does-it-save) · [Promotion rules](docs/promotion.md)

## Try it offline

Clone the repository and use a Python 3.12 or newer interpreter.

```sh
git clone https://github.com/simonsickle/grace.git
cd grace
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
grace demo --provider fixture --step
```

Press Return at each step, or omit `--step` to run straight through.
The fixture is a synthetic lookup table. It has answers for six discovery
questions and two shadow questions. It cannot answer the local probes. The
compiler, database and promotion rules are identical in live mode.

Use `--db watch.sqlite3` with a new filename for a cold run. Reusing a trained
database runs the offline probes again and preserves the evidence. The
default database is `.grace/grace.sqlite3` relative to the working directory.

**Restart without the teacher.** The demo process exits. The following command
opens the saved revision in a new process. It has no provider and ignores
inference credentials. Type a one-line menu and press Return, or pipe JSON in.

```sh
grace run normalize_menu
```

Try either of these documents, or invent your own.

```json
{"currency":"USD","unit":"dollars","items":[{"sku":"007","title":"  Tea  ","price":"3.50"}]}
```

```json
{"currency":"USD","unit":"cents","products":[{"id":"007","name":"Tea","amount":350}]}
```

Both yield the same JSON on stdout. The selected program, latency,
`provider_calls=0` and `model_calls=0` appear on stderr.

```json
{"items":[{"id":"007","name":"Tea","price_cents":350}]}
```

**Change one assumption.** These two files differ only in the unit. The first
contains a fresh three-item menu. The second has string dollar prices labeled
as cents. It must exit with status 2, report `literal mismatch (unit)` and
leave stdout empty.

```sh
grace run normalize_menu < examples/new-menu.json
grace run normalize_menu < examples/changed-unit.json
```

## Start with a prompt

This [runnable example](examples/prompt_menu.py) learns both menu formats.
The synthetic teacher sees only discovery and shadow questions. The developer
reserves the independent answers before training. The last menu is new.

```python
import grace
from grace.demo import CENTS, DOLLARS, fixtures

read_menu = grace.prompt(
    "Normalize a USD menu. Require the requested currency. Keep item order and "
    "string IDs. Trim names and return exact integer cents. Reject missing prices.",
    name="read_menu",
    inputs={"menu": dict, "currency": str},
    output={"items": [{"id": str, "name": str, "price_cents": int}]},
    match=("menu.currency", "menu.unit", "currency"),
    policy=grace.Policy(min_shadow=1),
    provider=grace.Fixture([({"menu": m, "currency": "USD"}, y) for m, y in fixtures()]),
    db=":memory:",
)

for batch in (DOLLARS, CENTS):
    for menu, expected in batch.verified:
        read_menu.reserve({"menu": menu, "currency": "USD"}, expected)
    for menu, _ in [*batch.discovery, batch.shadow]:
        read_menu(menu=menu, currency="USD")

read_menu.provider = None
fresh = {
    "currency": "USD",
    "unit": "dollars",
    "items": [{"sku": "002", "title": "  Oolong ", "price": "4.09"}],
}
print(read_menu(menu=fresh, currency="USD"))
print(read_menu.last)
read_menu.close()
```

Run `python examples/prompt_menu.py`. The result contains `'price_cents': 409`
and the trace reports `provider_calls=0`.

* **Parameters** are required. Pass keywords or one equivalent dictionary.
  Use `dict` or `list` for a payload whose inner structure can evolve. Use
  `{"name": str, "quantity": int}` for an exact record and `[{"id": str}]`
  for an array of records. A missing, extra or mistyped declared parameter
  raises `grace.InputError` before anything leaves the process.
* **Output** can be a dictionary layout, a homogeneous list, a scalar type
  or a Pydantic model. Grace checks the whole answer, including every row.
  The live adapter sends the prompt, parameter schema and result schema
  separately from the untrusted JSON data.
* **Routing** uses the prompt, schemas, function identity, policy, explicit
  revision, input shape, field types and values pinned with `match`.
  Choose semantically important fields such as currency, unit or a ruleset
  version. Use `fn.contract` or `grace inspect NAME --contract` to see the task.
* **Storage** defaults to `.grace/grace.sqlite3`. Use a file for persistence.
  `fn.bind()` keeps the contract and opens a fresh offline binding.
  With `:memory:`, a new binding opens a separate empty database.

If you prefer a typed Python declaration, [the decorator example](examples/learn_menu.py)
uses `@grace.compile`. Its docstring is the prompt and its Pydantic return
annotation defines the result. [The CI jobs example](examples/ci_jobs.py)
learns entirely from supplied pairs.

## What happens when something changes?

| Event | Grace's response |
| --- | --- |
| New nested payload shape, field type or pinned value | Ask the configured teacher. Collect evidence for a separate guarded program. Existing formats keep running. |
| Local execution or result validation fails | Retry the request through the teacher. A valid, expressible fallback can quarantine the failing generation and start fresh discovery. An unsupported value stays on the teacher path. |
| Transport failure, HTTP 408, 429 or 5xx, malformed JSON or invalid result | Try the teacher once more by default with brief backoff and a reminder of the contract. Only a validated answer can enter discovery. |
| Explicit rejection, refusal or authentication failure | Stop. Never retry to bypass a refusal. |
| Model answer conflicts with a reserved or confirmed label | Raise `grace.EvidenceError`. The trusted label stays in effect, even if it arrived during inference. |
| Verified mismatch or `fn.correct(raw, trusted_answer)` | Quarantine the affected generation. Keep the counterexample as a regression. |
| Prompt, input declaration, output schema or policy changes | Use a separate revision. For changes outside the declaration, update the instructions and bump `revision` explicitly. |
| No provider or standalone export | Refuse unsafe requests. There is no remote fallback in the exported file. |

**Self-healing needs independent evidence.** Call `fn.reserve(raw, expected)`
before a candidate is frozen to queue checks for that format. Grace stores
these separately and runs the whole batch in one transaction after synthesis.
Alternatively, use `fn.verify(raw, expected)` once a candidate is in shadow.
Previously verified cases and corrections become regression checks for a
replacement. They cannot satisfy its fresh holdout requirement. Without new
verified evidence, a replacement keeps using the teacher or refuses offline.

Run `python examples/self_healing.py` to [watch a repair](examples/self_healing.py).
A new layout introduces two counters. A deliberately mistaken teacher picks
the legacy counter, and both early labels happen to agree. When that counter
starts returning `"retired"`, integer parsing fails. Grace falls back, learns
the current field, checks historical and fresh labels, then runs both formats
after a restart with no provider. For an explicit human correction, run
`python examples/recovery.py`.

**Silent changes are different.** If the same inputs now require a different
answer, offline code has no way to know. Put a rule version in the input and
pin it, or change the contract. To check for drift while connected, opt into
`audit_every=1000` on `grace.prompt` or `fn.bind`. Grace compares every
thousandth eligible local result per program with the teacher, across restarts.
Disagreement quarantines the program and raises `grace.AuditError` without
returning either answer. An audit is unverified and can also be wrong. Audits
are off by default and skipped when disconnected.

## Live teacher

Live calls are opt-in. Supply `OPENAI_API_KEY` through your secret manager
and choose a model with [Chat Completions JSON mode](https://developers.openai.com/api/docs/guides/structured-outputs).
The default root is `https://api.openai.com/v1`. A custom root must include
any required version prefix. Only loopback HTTP servers may omit TLS and a key.

```sh
export GRACE_MODEL='your-model-name'
grace demo --provider live
grace stats --db .grace/live.sqlite3
grace run normalize_menu --db .grace/live.sqlite3 < examples/new-menu.json
```

`--model` and `--base-url` override `GRACE_MODEL` and `OPENAI_BASE_URL`.
Use a key intended for the configured endpoint. In Python, pass
`grace.OpenAICompatible(model=..., base_url=..., api_key=...)` as the provider,
or implement `infer(task: grace.Contract, raw) -> object`. The teacher runs on a
miss, in shadow, or on an opted-in audit. Set `retries=0` to disable additional
attempts. The maximum is three retries. Explicit rejection or
exhausting the budget raises `grace.TeacherError`. The fixed fixture never retries the same lookup.

**Data boundary.** Live requests send the task, schemas and input to the
configured endpoint. SQLite stores the contract, raw examples, answers and
provenance in plaintext. Keep the database private. New files use owner-only
permissions on POSIX. Request telemetry omits credentials and raw payloads.
Inspection can reveal the prompt. Both inspection and export reveal
schema keys and declared literal values, so use nonsecret fields for `match`. No model-generated code is executed.

## What qualifies for deterministic execution?

The full [promotion criteria](docs/promotion.md) are executable checks. A
missed requirement keeps the teacher in control or produces an offline refusal.

| Stage | Required evidence or action |
| --- | --- |
| Observe | Stable answers and at least three distinct discovery outputs for one guarded format |
| Synthesize | Exactly one type-correct tree within the search limits that reproduces every complete output |
| Shadow | Teacher serves requests. Compare the entire candidate result and record disagreements |
| Verify | At least two fresh, independently labeled holdouts, zero mismatches and all retained regressions passing |
| Run | One matching promoted program, exact structure and semantic literals, valid result |
| Recover | `fn.correct(raw, trusted_answer)` quarantines the affected program and saves a regression. Replacements earn promotion on fresh evidence |

In both discovery and verification, **each unguarded output field must
vary**, and each transformation must actually change a value or its type.
Changing IDs alone cannot qualify a constant price. A literal fixed by the
guard may stay constant. If two fields always agree, supply a case that
separates them. Padded IDs are useful because copying and trimming otherwise
look identical.

Use `fn.observe(raw, expected)` to supply discovery pairs yourself. Only
discovery pairs enter search. Reordered rows, empty output arrays,
regrouped training records and duplicate answers cannot buy verification
credit. A failed holdout is retained as a regression and never enters search.
Teacher agreement alone cannot promote a program.

Use `grace.Policy` outside the function to tune thresholds, choose operations,
require a minimum number of independent shadow inputs, or restrict execution
to `mode="shadow"` or `mode="teacher"`. These settings are part of the revision.
Change `revision` explicitly when hidden assumptions change. The default
search caps are 32 examples, 512 aligned rows, 128 paths, 64 program nodes and
a cooperative 200 ms deadline. `fn.inspect()` and `grace inspect NAME --json`
expose blockers and field coverage.

## See the compiler

```sh
grace inspect normalize_menu
grace inspect normalize_menu --contract
grace stats
grace inspect normalize_menu --json
grace stats --json
```

The dollar program learned in a fixture run was

```text
items = map(input["items"], row -> {id = row["sku"], name = trim(row["title"]), price_cents = cents(row["price"])})
```

The cents program learned independently was

```text
items = map(input["products"], row -> {id = row["id"], name = trim(row["name"]), price_cents = row["amount"]})
```

Each program had three discovery examples, one unverified shadow match, two
independent holdout passes and zero mismatches. While the second format is
still cold, the demo sends another fresh dollar menu through the first program.

`inspect` shows exact object shapes, semantic literals, generations, sources,
evidence counts and counterexample IDs. If multiple revisions share a name,
choose a printed prefix with `--revision PREFIX` for run or export. Every CLI command
accepts `--db PATH` after the subcommand.

## Take the program with you

```sh
grace export normalize_menu --out normalize_menu.py
env -i "$VIRTUAL_ENV/bin/python" -I -S normalize_menu.py < examples/new-menu.json
env -i "$VIRTUAL_ENV/bin/python" -I -S normalize_menu.py < examples/changed-unit.json
```

The generated file includes the trusted execution kernel, guard data and the
promoted expression trees. It needs only Python's standard library. It
accepts one UTF-8 JSON document, or one per line with `--jsonl`. A refusal
stops the stream at the failing document. An export is a **frozen snapshot**.
After a correction, replace deployed copies by exporting to a new filename.
The exporter refuses to overwrite files or silently drop Pydantic constraints
it cannot enforce.

### Optional native export

Install the build extra in an environment with a working C compiler. It uses
Nuitka to compile the same generated Python file and package the runtime as
one host-specific executable. A clean target machine does not need a Python
installation. The one-file runtime unpacks into temporary storage at startup.

```sh
python -m pip install -e '.[native]'
grace export normalize_menu --native --out ./normalize_menu
env -i ./normalize_menu < examples/new-menu.json
python -m benchmarks.benchmark --native
```

The optional build was tested with Python 3.12, Nuitka 4.4.4 and Apple Clang
on macOS arm64. Rebuild on the target platform. Native compilation is outside
the normal Python install and test path.

## Other tasks use the same compiler

A single JSON value can be the input or output. This [text example](examples/text_key.py)
needs no model client, reference implementation or Pydantic class.

```python
import grace


@grace.compile
def text_key(value: str) -> str:
    """Trim the key and lowercase it."""


key = text_key.bind(
    db=":memory:",
    policy=grace.Policy(operations=("trim", "lower", "trim|lower")),
)
for pair in [(" Yellow ", "yellow"), (" Blue", "blue"), ("RED  ", "red")]:
    key.observe(*pair)
for pair in [(" SAVE ", "save"), (" Next ", "next")]:
    key.verify(*pair)

print(key("  ÉCLAIR  "))  # éclair
print(key.inspect()["formats"][0]["programs"][0]["expression"])  # lower(trim(input))
key.close()
```

Use a narrow grammar that fits the task. `trim|lower` enables composition in
that order. No candidate can introduce an operation outside your allowlist.
The default transforms are `trim` and `cents`. Other supported operations
include integer parsing, Unicode case conversion, list counting, exact
integer sums and boolean inversion. The [operation table](docs/promotion.md#the-language)
specifies the type and behavior of each one.

The [sensor example](examples/sensors.py) builds a nested record, maps
multiple channels and their arrays of readings, and sums frame sizes. It
requires a fixed header version and checks `streams[].unit` on **every**
channel. Run the saved program in a separate process, or export it.

```sh
python examples/sensors.py --db sensors.sqlite3
grace inspect normalize_batch --db sensors.sqlite3
grace run normalize_batch --db sensors.sqlite3 < examples/batch.json
grace export normalize_batch --db sensors.sqlite3 --out /tmp/grace-batch.py
```

`run` and `export` load a saved portable revision without importing your
application. If more than one revision matches the name, pass the prefix from
`inspect` with `--revision PREFIX`. In application code, the decorated callable
always uses its current contract.

## When to refuse

Grace can construct required nested Pydantic records, homogeneous lists
and native `str`, `int`, `bool` and `float` values. Maps preserve order and
cardinality. Exact money conversion accepts signed decimal text with no
fractional cents. It never rounds or goes through binary floating-point.

Keep subjective judgments, hidden account state, current exchange rates,
changing availability and side effects outside local execution. Finite
examples cannot prove purity or rule out unseen behavior. The language also
abstains on unsupported shapes, ambiguous mappings, arbitrary joins and
sorting. Custom Pydantic validators can run in the Python binding. Standalone
execution requires a plain schema the standard-library kernel can enforce.

## How many tokens does it save?

In the [reproducible token study](benchmarks/tokens.py), the teacher handled
eight requests to learn two formats. The next 1,000 ran locally. A second run
changed the prompt after request 504 to trim IDs. Both formats learned again
in nine more teacher calls. The runs used synthetic fixtures and independent
labels. No live provider was billed.

| Requests so far | Always infer, stable | Grace, stable | Saved, stable | Saved, revised |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,430 | 2,430 | 0% | 0% |
| 20 | 6,879 | 2,430 | 64.68% | 64.68% |
| 100 | 39,848 | 2,430 | 93.90% | 93.90% |
| 504 | 205,126 | 2,430 | 98.82% | 98.82% |
| 513 | 208,804 | 2,430 | 98.84% | 97.07% |
| 1,008 | 411,765 | 2,430 | **99.41%** | **98.52%** |

The revised run used 6,113 estimated tokens against its own 412,045-token
baseline. All revised outputs matched. Keeping the old prompt would have
returned stale IDs on **224 of the next 504 menus**.

These are estimates of message content and compact reference JSON using
`o200k_base`. Provider framing, hidden reasoning, discounts and caching are
excluded. Manual verification is separate from requests. Real savings depend
on input sizes, misses, audits and how often the rules change.

```sh
python -m pip install -e '.[study]'
python -m benchmarks.tokens
```

The tokenizer may download its public vocabulary on first use.

## Reproduce the checks

```sh
python -m pytest -q
python -m benchmarks.benchmark --count 1000 --seed 2026
ruff check .
mypy
python -m build
```

[The harness](benchmarks/workload.py) generates canonical menus first, then
encodes them independently. Discovery, shadow and verification sets are
disjoint. It creates the final set **after** both programs and the export are
frozen. A new interpreter has a teacher that counts and throws on any attempt.
The harness checks exact outputs, unchanged evidence and zero attempts. It
then removes the temporary training database and runs the export with an
empty environment, isolated mode and site packages disabled.

On arm64 macOS with CPython 3.12.16, `--native --count 1000 --seed 2026`
used eight synthetic teacher calls averaging 0.884 ms. The restarted process
served 1,000/1,000 exact results with zero attempts to call the teacher.
The median was 0.263 ms per call and p95 was 0.342 ms. The standalone Python
JSONL batch returned 1,000/1,000 exact results in 35.17 ms including startup.
The optional native executable matched all 1,000 in 401.7 ms including
unpacking. These are fixture measurements. The live adapter has been tested
against a local HTTP stub. Remote inference has not been verified.

The benchmark times calls end to end, including SQLite request accounting.
`stats` groups by configured provider. Cold and warm means measure successful
teacher and local paths up to telemetry insertion. Fallbacks count requests
that ask the teacher outside planned shadow comparisons and audits. Retries
are counted separately. The local fraction divides successful local results
by all requests, including errors. Fixture calls count toward
`provider_calls` and never toward `model_calls`.
