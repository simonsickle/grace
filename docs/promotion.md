# When a function can run locally

Declaring a prompt with `grace.prompt` or `@grace.compile` asserts that the
answer depends only on its arguments and a stable contract. Examples cannot prove that assertion.
Use `Policy(mode="teacher")` for changing facts or subjective decisions,
and `mode="shadow"` when you want to evaluate an idea without routing
traffic locally. The engine does not try to classify purity from keywords.

## Admission rules

All of these conditions are necessary for automatic local execution. There
is no confidence score and no weighted average that can mask a failure.

| Check | Default rule | Failure behavior |
| --- | --- | --- |
| Stable contract | Same function identity, input type, cleaned instructions, output schema, semantic paths, policy, explicit revision and language ABI | Start a separate partition |
| Determinism | The same input must not produce conflicting discovery labels | Block the format until a corrected revision |
| Expressibility | One typed result built from paths, records, maps and approved operations | Remain with the teacher |
| Identifiability | Exactly one consistent plan within the grammar, fitting the entire discovery set | Request distinguishing examples |
| Support | At least three distinct discovery outputs and at least two different values per output leaf | Keep observing |
| Cost | Bounded time, paths, rows, examples and program size | Discard partial search results |
| Independent validation | At least two fresh developer-verified outputs, with per-field variation and actual operation effects | Stay in shadow |
| No counterevidence | Zero mismatches, including all previous verified labels and corrections | Quarantine the generation |
| Permission | Automatic promotion enabled and any additional shadow minimum met | Continue serving via teacher |
| Request safety | Exactly one matching format, promoted status, valid structure and literals, successful execution, valid output | Call a configured teacher or refuse offline |

The current verdict is available in
`fn.inspect()["formats"][i]["programs"][j]["decision"]` and
`grace inspect NAME --json`. It lists the blockers, node count, distinct
shadow inputs and field coverage for each evidence split. For a format with
no candidate yet, read its `note`. For a quarantine, look at the program's
`note` and `counterexamples`. The recorded sample ID and output path locate
the problem without logging the customer's data.

## Set a policy

```python
import grace

policy = grace.Policy(
    mode="auto",
    min_discovery=6,
    min_verified=5,
    min_shadow=3,
    min_field_values=2,
    operations=("trim", "lower", "trim|lower", "integer", "count"),
    limits=grace.Limits(seconds=0.1, nodes=48, paths=128, rows=512, examples=32),
)
```

Pass `policy=policy` to `grace.prompt` or `bind`. This example raises the evidence requirements
and narrows the search budget. Defaults are three discovery examples, two
verified examples, no minimum unverified comparisons, two distinct field
values, 200 ms and 64 nodes. The other bounds above are the defaults.
Discovery and verification each require at least two cases. The time budget
is cooperative and applies to synthesis. It excludes network and storage time.
Output schemas and input shapes are limited to depth eight. Input objects
may have at most 64 keys at any level.

Declare semantic assumptions with `match=("header.version", "rows[].unit")`.
Every value at an array selector must exist and agree. A path with no values
supplies no literal evidence. Empty arrays still work when their other
guards are unambiguous and no literal depends on a missing row. Keys
containing literal dots or brackets cannot be addressed by this selector
syntax. They remain accessible to learned reads.

## The language

A program is a [typed expression tree](../src/grace/language.py) built from
`read`, `record`, `map` and `apply`. A map evaluates its child independently
in each element's scope. It preserves order and cardinality. Records can
contain other records and several unrelated arrays. Scalar parameters,
scalar results, lists and nested Pydantic models are supported. The schema
defines which fields to construct. Values must come from the input.
There are no generated constants, learned lookup tables, arbitrary imports,
loops over untrusted code or evaluation of source strings.

`read`, `record` and `map` are always available. The default unary operations
are `trim` and `cents`. Set `operations` to choose the complete set of permitted
transforms. A pipeline such as `"trim|integer"` applies the named operations
from left to right. Each pipeline has at most three steps. Include individual
steps separately to make them standalone alternatives. Up to 32 unique
entries are allowed. `operations=()` admits structural operations and scalar
copies only.

| Name | Input → result | Semantics |
| --- | --- | --- |
| `trim` | str → str | Strip surrounding Unicode whitespace |
| `lower`, `upper` | str → str | Python Unicode case conversion |
| `integer` | str → int | Parse signed ASCII decimal digits |
| `cents` | str → int | Exact signed decimal hundredths, no rounding |
| `text` | int → str | Decimal representation |
| `length` | str → int | Unicode code point count |
| `count` | list → int | Element count |
| `sum_int` | list[int] → int | Exact integer sum |
| `invert` | bool → bool | Logical negation |

Both parsers accept an optional leading sign and at most 1,000 digits in the
integer part. `cents` permits a decimal point followed by digits, with only
zeroes allowed beyond two fractional places. Exponents, separators and
spaces are rejected. Add an explicit `trim|cents` pipeline if the input
contract permits surrounding whitespace and your evidence demonstrates it.

The [enumerator](../src/grace/learn.py) considers compatible paths and
pipelines in increasing cost order. It fits each field separately and
propagates ties without enumerating the Cartesian product of all records.
Each record, map, transformation step and path component costs one node.
An empty path, meaning the current value, costs one node. Identical-looking
columns remain ambiguous. Even copy and trim are different rules until
evidence separates them. A declared literal fixes a path to one value, so
consistent transformations over that **same** pinned path are equivalent.
The shortest wins in that special case.

The [trusted kernel](../src/grace/portable.py) is the single operation
registry for search, type checks, local execution and export. To extend it,
add a pure bounded operation with an input type, result type and deterministic
failure behavior. Raise `Refusal` outside its domain. Review numeric and
Unicode semantics, add tests for ambiguity, malformed inputs and standalone
parity, then bump the language ABI when existing semantics change. A model
cannot install operations.

## What counts as evidence

Only the current generation's discovery pairs enter the enumerator.
`observe` labels discovery data. `verify` attests to an independently known
answer for a frozen candidate. A teacher prediction is never a verified
label. You are responsible for independent sourcing. The engine can detect
reuse, but cannot tell how a human obtained a label.

* Repeated inputs do not advance discovery. Output diversity ignores array
  order and repeated members for counting purposes. Exact comparisons always
  check the complete ordered result.
* A passing holdout must have a fresh input and a new canonical output.
  Empty output arrays earn no credit. At every mapped output path, the
  case must include a new element. Slicing or regrouping training rows or
  scalar values cannot earn a pass.
* On **each** split, every output leaf needs at least `min_field_values`
  different values unless its exact source path is fixed by a literal guard.
  Every transformation step needs a witness where it changes the type or
  value. A thousand IDs with the same price leave the price rule untested.
* Low-cardinality tasks can run out of distinct evidence. For example, a
  function with just two possible scalar answers cannot meet the default
  discovery and holdout requirements. Grace abstains.
* Shadow agreement can meet an optional traffic minimum. Replaying
  discovery examples or the same shadow input does not increase that
  minimum. It never grants holdout credit.
* The criteria are intentionally conservative. A few passing examples do
  not establish a statistical error bound. Raise the thresholds and supply
  adversarial boundary cases when errors are costly.

## Automatic verification and repair

`fn.reserve(raw, expected)` stores a developer-verified case separately in
SQLite. Its key includes the contract revision and an exact input fingerprint.
Register it before the next candidate freezes. For an existing shadow candidate,
use `fn.verify` directly. Reserving a previously consumed label cannot grant
additional credit. A discovery request that duplicates a reservation never
feeds that pair to the synthesizer. A teacher response that contradicts a
reserved answer, verified label or correction raises `grace.EvidenceError`.
This also applies when the correction arrives during inference. Scheduled
audits have their own disagreement rule below.

If a reserved input reaches the Python function before the next generation
and contradicts the active program, Grace quarantines that program. The
offline CLI refuses a conflicting result. Before writing an export, Grace
checks the promoted programs against their pending cases and refuses to
freeze a known contradiction. This grants no verification credit.

After synthesis the runtime tests the frozen program on pending cases for its
exact guard. Each answer is compared in full. A redundant pass is retained as a
regression with zero credit. A failed case quarantines the candidate. No caller
can see a temporary promotion in the middle of that transaction. A positive
`min_shadow` still requires fresh teacher comparisons. When this is zero, reserved
checks alone can confirm an unambiguous tree after enough discovery evidence.

For a previously unseen layout within an open input parameter, Grace records
a fresh discovery set. The original format stays active. If a matching promoted
program fails to execute or validate, the caller asks the teacher to handle
the same request. A schema-valid fallback starts a new generation if the
language can express the new example. This bounded check cannot grant local
execution. The new question counts only as discovery. A previously seen
question cannot become new training data. A value outside the grammar, such
as an exponent for the exact money parser, can remain teacher-only without
retiring a working program.

For a live teacher, `retries` counts additional attempts, from zero to three.
The default is one. Transport failures, incomplete or invalid structures and
transient HTTP failures are retryable. Explicit refusals, rejected input,
authentication errors and fixed fixture misses stop immediately. Each retry
gets fresh copies of the input and prompt plus a short format reminder.
Grace never sends the prior error text or invalid response back to the model.
Request statistics count every attempt, including unsuccessful ones.

## Optional drift checks

`audit_every=N` asks the teacher to also solve every Nth eligible request
to a promoted program. The counter is shared by connected, auditing callers
in SQLite and starts over for each new program. Offline calls, disabled
auditing, reserved inputs and failed local evaluations do not advance it.
The default of zero makes no extra calls. Scheduled checks send the request
to the configured provider, so allow for their privacy and inference costs.

An exact agreement is recorded as an audit and grants no verified evidence.
Disagreement commits a quarantine and raises `grace.AuditError`. If the teacher
cannot give a valid answer, the audited request raises `grace.TeacherError`
and leaves the program unchanged. A model is fallible. It can miss the same
change as the local program, or revoke good code with an incorrect answer.
Use an explicit ruleset version for known semantic changes.

## Corrections and revisions

`fn.correct(raw, trusted_answer)` requires an active, uniquely matching
program and a schema-valid answer that disagrees. A correction, failed
verified case or shadow disagreement revokes that generation in a SQLite
transaction. The next dispatch checks the database even when the lowered
function is cached. No transaction is held during inference. Late responses
from a revoked generation are excluded from discovery.

Only fresh discovery data can build a replacement. All previous verified
labels and confirmed corrections remain regression tests unless explicitly
superseded by a correction. Failed holdouts are never recycled into search.
Passing historical cases gives a new program zero promotion credit. Recovery
requires a fresh verification set. Other formats continue running.

A different policy or task revision starts a different partition. Use an
explicit revision bump for invisible changes such as a modified custom
validator. The Python binding looks up the current contract. The CLI runs
a saved revision without importing application code. With multiple saved
revisions, `run` and `export` require an unambiguous prefix. Treat exported
files as immutable releases. A later quarantine cannot recall their copies.
