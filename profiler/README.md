# dbldatagen-profiler

`dbldatagen-profiler` profiles one or more datasets into a portable JSON **profile**. A profile records the
structure needed to generate realistic synthetic data (schema, null rates, distributions, string patterns, keys,
constraints, and relationships between tables) without storing raw rows. dbldatagen, or any other generator, can
read the profile to produce benchmark data.

The package is a separate distribution that lives next to the `dbldatagen` source and is a member of the repository's
uv workspace. It does not change the `dbldatagen` package.

## Layout

```
profiler/
  pyproject.toml                  distribution `dbldatagen-profiler`
  src/dbldatagen_profiler/
    model/                        profile spec as pydantic models
    engines/spark/                baseline PySpark profiling engine
    engines/streaming/            incremental profiling with Spark Structured Streaming
    cli.py                        `dbldatagen-profile` command
  spec/
    profile.schema.json           JSON Schema generated from the model
    examples/                     hand-written example profiles
  tests/
```

## Running

From the repository root:

```bash
uv run --package dbldatagen-profiler dbldatagen-profile validate profiler/spec/examples/single_table.json
uv run --package dbldatagen-profiler dbldatagen-profile schema
make profiler-test
make profiler-lint
```

Profile one or more local datasets with PySpark:

```bash
uv run --package dbldatagen-profiler --all-extras dbldatagen-profile profile \
  --table customers=data/customers.parquet \
  --table orders=data/orders.parquet \
  --format parquet -o profile.json
```

The input format may be `parquet`, `csv`, or `delta`. `--max-top-values N` caps the frequent string values per column
(default 100; see [Frequent string values](#frequent-string-values)). PySpark is an optional extra; install
`dbldatagen-profiler[spark]` when using the engine as a library.

### Feature flags

Optional feature groups gate related proposal code behind a removable flag. Pass them as the `features` keyword on
`profile_tables` / `profile_dataframe`, or as repeatable `--feature NAME` on `dbldatagen-profile profile`. Unknown
names fail loudly. Allowed groups:

| Group | Scope |
|---|---|
| `text_composition` | K-supported numeric character shares and value/token lengths for free text |
| `pii_precision` | Street-suffix/direction columns are not addresses; fixed-width PII codes get literal-free patterns |

Ordered temporal pairs (`temporal_pairs`, rsi-0026) became default on 2026-12-10 after the accepted
benchmark `group-temporal-structure-s-c0eeb13`. The `temporal_structure` flag was deleted; passing
`--feature temporal_structure` or `features={"temporal_structure"}` now raises an unknown-feature error.

With a group off, profile output is byte-identical to a build without that group's code. Use
`dbldatagen_profiler.features.enabled(features, "text_composition")` (and the other names) to gate proposal code.
A group's code is removed after at most two benchmark rounds: either the behaviour becomes default (flag deleted,
behaviour kept) or the group is discarded (code deleted).

Categorical structure (rsi-0011, rsi-0016/0019, rsi-0025, rsi-0027) became default on 2026-12-14 after
`group-categorical-structure-s10-13daf21` and the passing idle-lane speed rerun
`speed-categorical-structure-s-23067da-20261214T011755Z`. Human overrides accepted the wanderbricks
real-holdout gap and the retail partial-copy increase; see entries 343–347 in [the decision log](rsi/log.jsonl).
The `categorical_structure` flag was deleted; passing `--feature categorical_structure` or
`features={"categorical_structure"}` now raises an unknown-feature error.
See [Categorical structure](#categorical-structure) for the default behavior.

`pii_precision` (rsi-0029) narrows two detection rules. An address name hint (`street`, `address`) is dropped only when
the column name also contains a component word (`type`, `suffix`, `prefix`, `dir`, `direction`) and at least 95% of the
sampled values are USPS-style street suffixes or directions (`St`, `Ave`, `Blvd`, `Ct.`, `N`, `West`, ...;
case-insensitive, trailing period ignored), as in `ca_street_type`. Such a column still publishes only top values in that vocabulary and no
patterns; every other value stays unpublished, however often it occurs. A column whose values all share one length, contain
no whitespace, and embed PII spans (email, phone, SSN, card) in at least 20% of sampled values is classified as an
`other` direct identifier instead of free text: it publishes no values and no literal characters, only patterns of
character classes, as in `i_formulation`. Detection uses the deterministic 10,000-row sample, so a value outside the
sample can change the classification.

String fidelity (rsi-0010, rsi-0024) became default on 2026-12-30 by human override. Its second benchmark round,
`group-string-fidelity-s-fcdc3e3` (run 828193037648428), was rejected on `accuracy_mean` (+0.0016 against a +0.01 bar),
but every real holdout improved: tpcds gap -0.025, wanderbricks -0.012, simulated_retail -0.003, with no regressions;
see entries 352 and 354 in [the decision log](rsi/log.jsonl). The `string_fidelity` flag was deleted; passing
`--feature string_fidelity` or `features={"string_fidelity"}` now raises an unknown-feature error.
See [String patterns](#string-patterns) for the default behavior.

Numeric fidelity (rsi-0023, P1.4h) and identifier statistics (rsi-0021) became default on 2026-12-31 after the combined
benchmark `group-num-ident-s-4d79a87` (run 920737971802283). Accuracy mean improved +0.0169 [0.0127, 0.0217], mostly on
edge (gap -0.100), with tpcds gap -0.017 (`ss_store_sk` marginal 0.66 -> 0.99) and nyctaxi zip repetition 0.31 -> 0.99.
The run was rejected only by the single-seed privacy backstop on an underpowered tpcds `customer_address` linkability
attack (pooled -0.016 [-0.811, 0.599]); a human accepted that as noise, and graduated `numeric_fidelity` despite the
numeric dataset staying inconclusive over two rounds (gap +0.0035, CI high 0.021); see entries 367 and 369–371 in
[the decision log](rsi/log.jsonl). The `numeric_fidelity` and `identifier_statistics` flags were deleted; passing either
name to `--feature` or `features=` now raises an unknown-feature error. See [Value encoding](#value-encoding) (exact
decimal quantiles and numeric `top_values`) and [Identifier repetition](#identifier-repetition) for the default behavior.

```bash
uv run --package dbldatagen-profiler --all-extras dbldatagen-profile profile \
  --table customers=data/customers.parquet \
  --feature text_composition \
  --feature pii_precision \
  -o profile.json
```

### Frequent string values

The batch engine emits up to `max_top_values` `string.top_values` (default 100), ordered by frequency and then value,
only when the full column has at most `max_top_values` distinct non-null values and the emitted k-safe values cover at
least 90% of its non-null population. Each value is counted exactly, occurs at least `privacy.min_value_count` times,
and its frequency uses that population. Set the cap with `profile_tables(..., max_top_values=N)` (also on
`profile_dataframe`) or `dbldatagen-profile profile --max-top-values N`; it is a profiling option, not part of the
profile. On Spark 4.1+, exact counts are folded into the existing chunked aggregate with
`approx_top_k(..., max_top_values + 1, max_top_values + 1)`; older sessions use the grouped fallback. The extra slot
accounts for null, so every eligible non-null value stays tracked, and the exact distinct count decides eligibility.
Values are omitted when enumerations are suppressed or PII detection is disabled, and from direct identifiers,
secrets, free text, and columns covered by a PII policy rule. Nested values use their nested population for both the
threshold and frequency. Wider tables and nested levels apply the linkage guards described below to prevent
high-dimensional combinations of individually frequent literals from recreating rare row pairs.

### Categorical structure

Three changes apply by default. The first two use the `max_top_values` cap for eligibility.

- **Wide categorical levels.** Levels with at most 16 eligible string columns behave as above. Wider levels no longer
  emit nothing. Columns are ranked by emitted cardinality (residual and null buckets count), then coverage, then schema
  position. Up to 50 eligible columns, a column is admitted only when, for every already admitted column and for every
  integer column with 2 to 64 distinct values or boolean column in the same level (the sampler reproduces those values
  exactly), independent sampling of the two would put at most 0.005 of its mass on real cells with fewer than
  `privacy.min_value_count` rows.
  Zero-count cells count as below k, which rejects duplicate columns and other structural zeros. Every cell involving a
  residual bucket also counts as below k, because patterns can regenerate a real tail value while the bucket hides its
  exact joint count. Above 50 columns, columns are admitted while the product of their cardinalities stays within
  `row_count // privacy.min_value_count`. A candidate's pair with a partner is skipped when marginals alone prove it
  safe (a cell holds at least `n_a + n_v - row_count` rows). A candidate with more than 16 partners that cannot be
  proven safe this way, booleans included, is not admitted. All of a level's remaining pairs, at most
  `50 * 49 / 2 + 50 * 16 = 2,025`, are counted in one stream of 300-pair grouped scans over the cached level frame,
  so at most seven scans. On small tables this admits little: at 500 rows, `nested.wide` admits no extra column.
- **Categorical pairs.** The engine measures bias-corrected Cramér's V for at most 32 pairs of top-level string or
  boolean columns with 2 to `max_top_values` distinct values, chosen in schema-distance order and counted in one
  grouped job per table. ID/key-named columns, detected direct identifiers, secrets, and free text, columns covered by
  a non-`keep` PII rule, detected two-column quasi-identifier sets, and pairs of two detected quasi-identifiers are not
  candidates. V uses only non-null cells with at least `privacy.min_value_count` rows; pairs with V below 0.1 are
  omitted, and each column joins at most one emitted pair, the strongest. A pair is emitted only when its worst-case
  coupled mass `p_a * p_b + V * min(p_a, p_b)`, summed over its below-k cells in the sampler's buckets (emitted top
  values or booleans, a residual bucket, and null), stays within 0.005. Here, unlike wide-level admission, zero-count
  cells do not count: mass moved onto a combination absent from the real data copies nothing. Real cells with 1 to
  `privacy.min_value_count - 1` rows and residual cells with real rows still count, so exact functional dependencies
  can emit V while pairs with rare real combinations cannot. When the complete grid of published string values (and
  null row or column, when present) has no below-k real cell, the dependency also includes every k-safe joint cell
  whose values appear in both columns' `top_values`, plus a residual count. The residual and every published-value
  marginal remainder must be zero or at least k; otherwise the coefficient remains but its cells are withheld.
- **Key / foreign-key vocabulary.** Discovered keys and foreign keys normally drop `string.top_values` (and any
  patterns that only covered the residual beside them) so join identifiers stay out of the profile. Already-emitted k-safe categorical top values are kept only with affirmative categorical evidence on both sides of
  a small FK lookup: the column must be a discovered foreign key (not a primary/unique key), its parent key's distinct
  count must be at most `max_top_values`, both the child and parent key names (lowercased) must equal an allowlisted
  lookup concept (`country`, `region`, `state`, `province`, `currency`, `language`, `locale`, `status`, `category`,
  `type`, `segment`, `channel`, `tier`, `department`) — whole-name match only, no token or substring matching —
  neither name may be id/key-like (`id`, `key`, `*_id`, `*_key`), and every emitted value must be categorical-shaped
  (letters, spaces, and basic punctuation only — no digits). Lexical shape alone cannot tell `France` from `Alice`,
  so all-letter usernames, handles, person-name dimensions, and non-allowlisted labels stay suppressed. Exact
  `country`→`country` / `status`→`status` FKs qualify; `user_type`, `customer_status`, `owner_country`,
  `customer`→`customer`, `username`→`username`, `customer`→`customer_id`, short alphanumeric ids like `C1042`, and
  UUID / numeric-string FKs stay suppressed even when k-safe. Direct identifiers, secrets, free text, and
  PII-policy columns never publish literals here — profile-time protection clears them first. Numeric and temporal
  key extrema stay suppressed either way. Flag off keeps byte-identical key suppression.

The 0.005 margin is half of the frozen guard's 0.01 copy-rate excess threshold.

### String patterns

The batch engine emits up to five `string.patterns` per string column (top-level or under structs only), with
coverage. Each value maps to a character-class signature: runs of upper case,
lower case, and digits become `[A-Z]`, `[a-z]`, and `\d` with the shortest and longest run seen, so `ABC-1234`
becomes `[A-Z]{3}-\d{4}`. A coarse signature that merges letters and digits (for example `[0-9a-f]{32}`) is used
when it covers more rows. A shape is emitted only when it covers at least `min_value_count` rows and its shortest
matches alone number at least max(`min_value_count`, 10^6) strings, so a pattern never singles out a value. Short
codes of at most 5 characters are the exception: a pattern made only of `\d`, `[A-Z]`, and `[a-z]` runs (such as
`\d{5}` or `[A-Z]{3}`) needs more than 10^4 strings and at least `min_value_count`, except on columns detected as
sensitive or covered by a PII policy rule. A language of 10^4 strings or fewer (`[A-Z]{2}`, `\d{4}`) can be listed in
full, and a listed string may equal a sensitive value of another column, such as a two-letter comment, so such codes
are not emitted. A short-code language is still close to a list of values, so the values of these shapes are counted
too (with the same 4096 bound), and a short code below 10^6 strings is emitted only when those counts are exact and
every value occurs in at least `min_value_count` rows. Values longer than 256 characters or with more than 24 runs are
left to the fallback.

A shape may split once into two patterns by a run length that most of its rows share, such as house numbers that are
mostly four digits: `\d{4}[ ][A-Z][a-z]{3,5}` and `\d{1,3}[ ][A-Z][a-z]{3,5}` instead of one
`\d{1,4}[ ][A-Z][a-z]{3,5}`. Both parts need at least `min_value_count` rows, and each must pass the same language and
short-code rules as any other pattern, so splits add no literals and no smaller languages than those rules allow.
Every string column, top-level and nested, with at least `min_value_count` non-null values also publishes
`string.length.stddev`; neither adds a Spark job.

Shape counts take one sketch-only Spark job per table: `approx_top_k` on Spark 4.1 and later, an exact grouped count
on older versions. The counts are not folded into the column aggregate, because Spark plans that aggregate's exact
distinct counts with one group per distinct value, and every group would hold every sketch (measured at 80 s against
1 s for 56 sketches on 100,000 rows). Free-text columns are not counted, nor are columns with fewer than
`min_value_count` values or whose `top_values` cover every value; the short-code count is skipped when no value has at
most 5 characters. At most 4096 distinct signatures are tracked per column and level, and a level whose counts are not
exact emits no patterns.

On columns detected as direct identifiers, secrets, or free text, covered by a PII policy rule, or named with a dot
(their dotted PII path is ambiguous), and on every column when PII detection is off, patterns carry no data
characters as literals: letters and digits are always classes, structural punctuation (`@ . - _ / : + ( ) ,` and the space,
written `[ ]`) stays literal because it is formatting rather than data, other punctuation becomes `[^\w\s]`, other
whitespace becomes `\s`, and other non-ASCII characters become `.`. Elsewhere, other characters stay literal (each occurs in every row of a
shape with at least `min_value_count` rows), spaces are written `[ ]`, and other whitespace `\s`. Patterns use only
literals, classes, `\d`/`\w`/`\s` and their negations, `.`, and `{m}`/`{m,n}` quantifiers. When a column emits
`string.top_values`, those values are not counted, so pattern coverage describes only the remainder they do not cover;
on key and foreign-key columns whose top values are suppressed, patterns are dropped too.

Email-like values (exactly one `@` and a domain of ASCII letters, digits, dots, and hyphens) also have their domain
counted, in the same job and with the same 4096 bound. Each exact domain shared by at least `min_value_count`
rows gets its own pattern, with the local part as classes and the domain as a literal (`[a-z]{4,8}@example\.com`);
rows with rarer domains keep the class-only domain shape. Domains are skipped on columns covered by a PII policy rule.

Rule for patterns on direct identifiers, secrets, and free text: every letter and digit is a class, apart from at
most one literal email domain that ends the pattern right after `@` (letters, digits, `-`, and escaped dots, such as
`@example\.com`). The producer emits a domain only when at least `min_value_count` rows of the column share it. Strict
profile validation accepts that suffix and still requires the pattern itself to cover `min_value_count` rows; it
cannot see the rows behind the domain, so the producer's count is what makes it k-safe.

### Identifier repetition

Top-level string, `int`, and `bigint` columns that are not keys or foreign keys, have no `top_values` or histogram,
and are not dropped or suppressed by a PII policy get `repetition`. Each bucket counts the distinct values that occur
1, 2, 3-4, 5-8, ... times; a range covering fewer than `privacy.min_value_count` distinct values merges into the next
one, and a sparse tail merges into the last bucket. Only counts are published, never values. It costs one extra Spark
job per table with an eligible column.

### Streaming

`dbldatagen_profiler.engines.streaming` profiles data as it arrives. Each micro-batch is reduced to a mergeable
state (one Spark aggregate per nesting level, like the batch engine), and states are merged on the driver:

```python
from dbldatagen_profiler.engines.streaming import StreamingProfiler, merge_states, profile_states, state_for_dataframe

profiler = StreamingProfiler({"orders": spark.readStream.schema(schema).parquet(path)}, checkpoint_dir="ckpt")
profiler.start()               # writeStream.foreachBatch, trigger "availableNow" (default) or e.g. "30 seconds"
snapshot = profiler.profile()  # spec-valid profile of every batch merged so far; callable at any time
profiler.await_termination()
profiler.stop()

state = merge_states(state_for_dataframe(df_a), state_for_dataframe(df_b))  # a batch DataFrame as one micro-batch
profile = profile_states({"orders": state})
```

From the command line, for file sources:

```bash
uv run --package dbldatagen-profiler --all-extras dbldatagen-profile stream \
  --table orders=data/orders --format parquet --checkpoint ckpt --trigger availableNow -o profile.json
```

With an interval trigger the command runs until interrupted and rewrites `profile.json` every 10 seconds.

The streaming engine requires pyspark 3.5 or later (for Spark's `hll_sketch_agg`); `StreamingProfiler` and
`dbldatagen-profile stream` fail with a clear error on older versions. The batch engine still supports pyspark 3.4.1.
Quantiles, string `top_values` and `patterns`, and cross-column dependencies are batch-only because streaming
checkpoints do not retain mergeable percentile sketches, exact value or shape counts, or cross-column moments.
String `length.stddev`, numeric `top_values`, and `repetition` are also batch-only for now. Discovered primary and unique
keys, relationships (with fan-out and
`conditioning`), and the literal suppression on key and foreign-key columns are also batch-only: the streaming engine
does no key or foreign-key discovery, so its key columns keep min/max literals. Streaming parity for these fields is
follow-up P3.1b.

A snapshot equals the batch profile of the same rows on these statistics: row count, null fraction, nested
`value_count`, numeric and temporal min/max (lossless for decimal and int64), string and collection length
min/max/mean, and boolean true fraction. Numeric mean/stddev and collection length stddev are merged in floating
point (Chan et al.) and match to rounding error. Distinct counts come from Spark's built-in HyperLogLog sketch
(Apache DataSketches HLL, lgConfigK 12) and are marked `exact: false`. Merging sketches is order-independent, so
the estimate does not depend on how rows are split into batches. DataSketches documents the relative standard error
of a merged HLL sketch as about 1.04/√K with K = 2^lgConfigK, which is 1.63% at lgConfigK 12 (`DISTINCT_RELATIVE_ERROR`).
The tests check estimates over 200,000 distinct values against three times that error.

State is written atomically, as versioned JSON, to `<checkpoint>/<table>/state.json` after every batch, with the set
of merged batch ids; the file and its directory are fsynced. Spark's own checkpoint is `<checkpoint>/<table>/spark`.
A batch whose id is already merged (a replay after a crash) is skipped, so restarts neither double-count nor lose
batches, in whatever order batches arrive. Loading a checkpoint never executes code; a tampered file or an unknown
version fails with a clear error. In the file, sketches are base64, int64, decimal, and exact length totals are
decimal strings, and floats are `float.hex` strings. The checkpoint must be on a local filesystem.

PII detection runs on the first `pii_warmup_rows` rows (default 10,000) in arrival order. Once a table has seen that
many rows the detection result is frozen, so later batches do not change semantic labels, and the raw rows are
dropped from the checkpoint. Arrival order is the micro-batch id, then, within a batch, the file sort key (file
modification time, file path) and the row position in the file. A stream cannot wait for data that might arrive
later, so rows in a later batch never enter the warmup set, even if their file has an earlier name or modification
time. A file that arrives after the freeze is still profiled into every statistic, but it never changes the frozen
labels. Spark's file source takes files in modification-time order, so for files present when the stream starts the
frozen labels do not depend on how the files are split into micro-batches. Row position is the Parquet row index;
for JSON, rows within a file are ordered by the batch engine's xxhash64 sampling key. For non-file sources, rows
within a batch are ordered by that sampling key alone. When a table has no more rows than the warmup, the sample is every row, as in the batch engine, so semantics
and quasi-identifier sets equal the batch profile's. Until the warmup ends the checkpoint holds those raw rows as
JSON; keep the checkpoint directory as private as the source data. Values of interval (other than day-time),
variant, and spatial types are not kept in the sample. Snapshots follow the same privacy rules as batch profiles. A
PII handling policy (`pii_policy`) is not supported yet.

## The profile spec

The spec is defined by the pydantic models in `dbldatagen_profiler.model`. `profiler/spec/profile.schema.json` is
generated from them so that engines in other languages can validate their output. After changing the model,
regenerate it with:

```bash
uv run --package dbldatagen-profiler dbldatagen-profile schema -o profiler/spec/profile.schema.json
```

A test fails if the committed schema is out of date.

A profile contains:

- `spec_version`, `created_at`, `engine` (name and version), a `privacy` block, and optional `source` metadata.
  Source metadata describes where the data came from and how it was sampled; it never holds data values.
- `tables`: each table has a `row_count` and at least one column, plus optional `primary_key` and `unique_keys`
  candidates with a confidence, `check_constraints` (range, enumeration, column comparison, or SQL expression with a
  `dialect`, each with the fraction of rows that satisfy it), and pairwise `dependencies` (Pearson, Spearman,
  Cramér's V, correlation ratio).
- `columns`: each column has a `logical_type`, the `source_type` string, `nullable`, and `null_fraction`. Optional
  blocks add the distinct count, a cardinality bucket, and type-specific statistics: `numeric` (min, max, mean,
  stddev, quantiles, histogram, typed top values), `string` (lengths, regex patterns with coverage, top values),
  `temporal`, `boolean`,
  and `collection_length` for arrays and maps. Struct, array, and map columns describe their nested fields in
  `children`.
- `relationships`: foreign keys from child columns to parent columns, with coverage, confidence, and fan-out. Fan-out
  counts child rows for every parent key, including keys with none; child keys that match no parent are left out and
  show up in `coverage` instead.
- The batch Spark engine verifies a bounded, name-led set of primary and unique-key candidates using exact non-null
  uniqueness. It then verifies type-compatible, name-matched inclusion dependencies across tables. Only complete
  inclusion dependencies are emitted; fan-out is omitted unless at least `privacy.min_value_count` parent keys support
  it. Exact numeric, temporal, and string literals are suppressed on discovered key and foreign-key columns. Names
  must tie the child column to the parent key or table (`customer_id` for `customers`, a shared `_sk` stem); bare
  `id`/`key` columns never match across tables. At most 16 key candidates are checked per table. Spark work: single-column
  keys come from the profile's exact distinct counts (no job); composite candidates take one aggregate per table, and
  only when no single-column key holds; all name-matched child candidates of one parent key are verified (inclusion,
  coverage, fan-out) in one Spark action.
- `relationships[].conditioning`: for each discovered foreign key, the Spark engine scores up to 8 parent columns whose
  values the parent already publishes (string `top_values` or integer histogram bins) and up to 8 published child
  categoricals, in one grouped Spark action per parent key, shared by every relationship that references it. It keeps the parent column with the largest effect
  that passes a test at the 0.001 level: one-way ANOVA (exact F test) of `log1p(fan-out)` across cells, or chi-square of the child
  categorical's distinct-parent counts across cells. The log scale and parent counts keep a few heavy parents from
  passing as an attribute effect. Each cell covers at least `privacy.min_value_count` parents and carries the mean
  fan-out. A cell is dropped, and its parents fall back to the global fan-out, when fewer than `min_value_count` of
  its parents have children or one parent holds more than half of its children. `contributing_parents` and `stddev`
  are added only when at least `2 * min_value_count` parents in the cell have children. Child values need
  `min_value_count` child rows and distinct parents, must be published child `top_values`, and are kept for a cell
  only when they cover at least 90% of its non-null children.
- `dependencies`: the Spark engine computes Pearson correlation for at most 64 top-level numeric/temporal pairs in a
  separate aggregate: one additional Spark job per table when candidate pairs exist, with at most 128 expressions.
  Keeping those expressions out of the marginal aggregate prevents wide tables from exhausting the driver. Pairs are
  selected deterministically by increasing distance in schema order, then by the left column's schema position, so
  adjacent columns are considered first and a 200-column table does not generate every possible pair.
  Temporal-temporal and conventionally named ID/key pairs are not candidates, and correlations with absolute value
  above 0.999 are omitted. A dependency requires at least
  `privacy.min_value_count` paired finite values and a finite correlation. Numeric values are converted to doubles;
  dates to UTC epoch days; timestamps, timestamp-without-time-zone, and times to UTC epoch seconds. The profile
  contains only the aggregate coefficient and column names, never source values or row samples. Dependencies are
  batch-only.
- `semantic`: optional PII class, sensitivity, confidence, and value-free detection evidence. Each evidence entry is a
  `method` from a fixed set (`EvidenceMethod`, e.g. `column_name`, `email`, `luhn`, `sample_uniqueness`) and its sampled
  `match_rate`; unknown methods are rejected. Tables may also record sampled pairs and triples that behave as
  quasi-identifiers.

Only the basic schema, row count, and null information are required; engines can add the other blocks over time.

### Value encoding

Literal values (min, max, quantiles, histogram edges, range bounds, enumeration values) follow the column's
`logical_type`:

| Logical type | Encoding | Example |
|---|---|---|
| `decimal`, `int64`, `uint64` | canonical decimal string, so no precision is lost | `"9223372036854775807"`, `"-0.50"` |
| other integers | JSON integer | `42` |
| `float32`, `float64` | JSON number | `1.5` |
| `date` | `YYYY-MM-DD` | `"2026-11-06"` |
| `time` | `HH:MM:SS[.fffffffff]` | `"08:30:00"` |
| `timestamp` | `YYYY-MM-DDTHH:MM:SS[.f]` with `Z` or `±HH:MM` | `"2026-11-06T08:30:00Z"` |
| `timestamp_ntz` | the same without an offset | `"2026-11-06T08:30:00"` |
| `string` | JSON string | `"gold"` |
| `boolean` | JSON boolean | `true` |

Producers emit exactly six fractional digits when a temporal value has a non-zero sub-second
component (e.g. `"2024-02-04T16:27:43.791440Z"`) and omit the fraction otherwise. Consumers parse
1–9 fractional digits via `parse_temporal` so odd lengths from older profiles still load on Python 3.10.

The Spark profiler requests numeric quantiles on the dense grid `[0, 0.01, 0.02, ..., 1]` and temporal quantiles on
`[0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]`, both with `percentile_approx` accuracy 10,000. When
`privacy.extremes` is `suppressed`, it omits the `q=0` and `q=1` points along with min and max.
Quantiles require at least six times `privacy.min_value_count` (k) non-null values. The grid is then thinned in order:
an interior point is kept only if the interval from the previous kept point and the interval to `q=1` each hold at
least k rows (`non_null * width >= k`). With k=10, numeric columns keep all 101 points from 1,000 non-null values and
six points at 60. Tables with more than 50 top-level numeric columns also keep numeric points at least 0.05 apart (a
1/20 grid), which keeps a 200-column profile at about 1.6 times the size of the 11-point grid.

Strict validation (`load_profile(..., strict=True)`, which the profiler applies to its own output) checks the same rule
on the published points: every interval between adjacent quantiles, including the intervals to `q=0` and `q=1`, must
hold at least k non-null rows. Lenient loads apply only the six-times-k floor, so older profiles still load.

Spark merges executor partial results in task-completion order. For floating-point sums and `percentile_approx` sketches
the order changes the result, so distributed moments and quantiles can differ between runs. To keep profiles repeatable,
every column with at most 1,000,000 non-null values (`_DETERMINISTIC_MAX_VALUES`) gets its mean, standard deviation,
quantiles, length mean and standard deviation, and boolean true fraction from one extra aggregate per table (or nested
level). That aggregate runs in one task: the input (after any explode) is coalesced to a single partition and sorted by
the aggregated values, because row order inside a partition read from a shuffle is not stable between runs. Pearson
pairs whose columns are both under the threshold share that aggregate. The same rows give byte-identical profiles
however they are partitioned or ordered; the cost is a single-task sort of up to 1,000,000 rows per table and nested
level, a cap chosen to bound that sort's time and memory on wide tables. Columns and pairs above the threshold share one
distributed aggregate; their moments and quantiles may vary slightly from run to run. Counts, distinct counts, min, max,
and histograms are exact and stay in the distributed aggregates.

`percentile_approx` computes through double, which loses digits beyond 15 and overflows at the `decimal(38, s)`
extremes, so a sketch can lose or drop their quantiles. Decimals with precision above 15 and at most 1,000,000
non-null values take exact quantiles in the same single-task aggregate instead: the value at the
nearest rank `max(1, ceil(q * non_null))` of their sorted values for every grid point, then the same k thinning and
extremes suppression. The sort holds the column's non-null values in memory in that one task.

On Spark 4.1+, numeric columns, top-level and nested, with 2 to 1,024 exact distinct values also
use folded `approx_top_k` counts from the existing aggregate. The profiler emits typed `numeric.top_values` only when
values occurring at least k times cover at least 90% of the non-null rows; remaining mass continues to use the
column's histogram or quantiles. Under suppressed extremes, exact min and max values are removed before the coverage
gate. Int64 and decimal atoms use the same lossless string encoding as other numeric literals, and PII-protected
columns publish no atoms.

Integer columns with 2 to 64 distinct values get an exact histogram instead of quantiles. Spark 4.1+ folds their
counts into the same chunked aggregate as string counts; older sessions use one grouped fallback job per table or
nested level. Each bin starts as one value and
merges with its upper neighbour until it holds at least k rows. When `privacy.extremes` is `suppressed`, the outer
edges are widened to the nearest multiples, strictly outside the data, of a power of ten one digit shorter than the
value range, and `generalized_outer_edges` is true; the histogram is omitted if the widened edges fall outside the
integer type.

`mean` and `stddev` are always approximate JSON numbers. Histogram bins are `[lo, hi)` except the last, which is
`[lo, hi]`. The edges span every profiled value, and `counts` are row counts, with `sampled: true` when they come from
a sample.

### Privacy

The `privacy` block records the policy the producer applied:

- `min_value_count` (default 10): a value may appear in `top_values` or an enumeration constraint only if at least this
  many rows hold it. The model checks `top_values` frequencies against the table's row count and null fraction, and
  each enumeration's `min_value_count` (the row count of its rarest value). String `patterns` must also cover at least
  this many values, and each histogram bin count must be at least this many (with absolute counts summing to the
  column's non-null count unless `sampled`). For nested columns, counts come from the column's `value_count` (the
  number of nested values its statistics cover); struct fields inherit their parent's count. A nested array or map
  child that has `patterns`, `top_values`, or a `histogram` but no `value_count` is rejected. Literals embedded in
  regexes are checked by the benchmark's privacy guard, not by the model.
- `extremes` and `enumerations`: `exact`, `generalized`, or `suppressed`. When suppressed, min/max statistics and
  range bounds (for `extremes`), or `top_values` and enumeration constraints (for `enumerations`), must be absent.

All raw-literal fields are optional, so a strict-privacy producer can leave them out. How many `top_values` a column
may publish is the batch engine's `max_top_values` profiling option (default 100), not part of the policy: the model
accepts any number, as long as each value meets `min_value_count`.

`numeric.top_values` describes frequent numeric atoms as typed `value`/`frequency` pairs. Int64 and decimal values
use the same lossless strings as numeric quantiles. Values must be distinct, their frequencies sum to at most one,
and every rounded frequency count must meet `min_value_count`; sensitive columns cannot carry numeric atoms. The
reference sampler draws these atoms first and uses the other numeric distribution statistics for the remaining mass.

PII detection is enabled during Spark profiling by default. Full-column validators require an 80% sampled match
rate; free-text span detection requires 20%; account IDs require 90% sampled uniqueness. A column-name hint alone
has confidence 0.30. Quasi-identifier search considers at most 12 moderate-cardinality columns and reports sampled
pairs or triples with at least 80% unique rows. Detection samples at most 10,000 rows using a seeded content hash.
Direct identifiers and secrets never retain literal-bearing statistics in the resulting profile.

Detection and keyed substitution can also run independently:

```bash
dbldatagen-profile pii detect --table customers=customers.parquet -o semantic.json
dbldatagen-profile pii substitute --table customers=customers.parquet \
  --profile profile.json --key-file key.bin --policy policy.yaml -o shareable
```

Substitution uses HMAC-SHA256 domains. Relationship-linked columns share a domain, preserving equality and joins;
nulls and empty strings are unchanged. Email domains are replaced by default because they may identify a group.
Discovered foreign keys are recorded in the profile's canonical `substitution_domains` list. A producer may also
declare a domain for semantically equivalent identifier paths, including nested and otherwise unrelated cross-table
paths. Domain names are either a member path (producers use the lexicographically first member) or an opaque
`domain_<n>` label. Names supplied through `SubstitutionOptions.domains` group columns but are not published or used
as HMAC input; substitution derives the member-path name. Sorted paths and the derived name are stable inputs:

```json
"substitution_domains": [{
  "name": "customers.contact.email",
  "columns": ["customers.contact.email", "customers.email", "orders.email"],
  "serialization_version": "v1"
}]
```

The default equality policy is `exact`: Unicode spelling, case, leading/trailing whitespace, and repeated whitespace
are significant, matching earlier releases byte-for-byte. Opt in with
`--normalization nfc_casefold_whitespace` to apply Unicode NFC, Unicode case-folding, trim, and whitespace collapse.
Because that can merge distinct source values, substitution fails by default and reports the domain and collision
count. `--normalization-collisions report` explicitly accepts the merge and records
`normalization_collisions` in the value-free report. Use that mode only when those spellings represent one identity.

HMAC input serialization is versioned as `v1`: UTF-8 bytes of
`domain + U+001F + normalized-value + U+001F + decimal-retry-counter`. The version is recorded on every domain and
in the substitution report. Fixed golden vectors protect this contract across Python and Spark upgrades. Changing
the key, domain name, normalization policy, serialization version, or value intentionally changes the mapping.

The default PII policy substitutes every sensitivity, including quasi-identifiers. Postal codes, cities, and other
categorical quasi-identifiers receive keyed surrogates that preserve equality, frequencies, distinct counts, and
joins. Dates of birth use an entity-keyed date shift. This keeps those statistical properties, but discards the
original geography and ordering semantics; choose `generalize` or `keep` when those semantics are required. Print the
default policy with `dbldatagen-profile pii policy --default`.

Date-of-birth surrogates changed from the previous release: the entity-keyed shift now excludes zero, so a substituted
DOB is always changed when `date_shift_days` is positive.

Policies are JSON or YAML mappings. A fully-qualified column rule (including nested paths) wins over a PII-class rule,
which wins over a sensitivity rule. The default `min_confidence` is 0.25, so name-only detections are substituted.
Direct identifiers and secrets are never skipped for low confidence. Other detections below the configured threshold
are reported as `skipped_low_confidence` and left unchanged unless a class or column override names them. Linked FK
columns use one action for the whole substitution domain
(`drop` > `suppress` > `substitute` > `perturb` > `generalize` > `keep`); conflicting explicit rules are rejected.
One explicit `keep` in an FK group is therefore overridden by a stricter action elsewhere in that group. Dropping one
detected member also drops linked columns with no detected semantic, just as other FK-group actions propagate to
preserve join consistency. Available actions are `substitute`, `perturb`, `generalize`, `suppress`, `drop`, and
`keep`. Generalization parameters include `prefix_length`, `date_granularity` (`month` or `year`), and `bucket_width`.
`perturb` is opt-in only (absent from the default policy) and keeps Pearson correlations on sensitive numeric and
temporal columns. It is allowed on quasi-identifiers, or via an explicit column rule when detection missed a column,
for int/long/short/byte/float/double/decimal and date/timestamp/timestamp_ntz types. It is rejected on direct
identifiers, secrets, free text, primary/unique keys, any column in an FK-linked substitution domain (perturbing either
side would break joins), and on strings, booleans, binary, or nested containers. Nested numeric/temporal leaves stay
rejected for now (follow-up). Modes: `noise` (default) adds keyed Gaussian noise with
`sigma = noise_ratio × population_stddev` (`0 < noise_ratio ≤ 1`, default `0.1`), drawn from
`HMAC(key, domain, entity)` where `entity` is the table primary key when present, otherwise a row content hash plus an
occurrence counter so duplicate rows still get independent noise; equality is not preserved. Without a primary key the
perturbed multiset is deterministic across reshuffles, though the row order of exact duplicates may vary. Expected
Pearson attenuation is stated per column as `1/sqrt(1+noise_ratio²)`. A pairwise correlation between two perturbed
columns is scaled by the product of those per-column factors (`r/(1+ratio²)` when both use the same ratio). Column stddev is computed with Spark aggregates (double; it only scales
sigma). Integer and decimal columns then apply noise/affine in exact Decimal/int arithmetic without collecting the
column to the driver (affine `a` is a rational with a bounded denominator). Exact-type Gaussian noise fills digits
below float precision from extra HMAC bytes so low-order digits cannot pass through when sigma is large. Values are
then rounded or quantized to the column type, with overflow clamped only to the type range, never to the observed
min/max. Affine on float/double preserves Pearson exactly (sign-preserving); on
integer/decimal columns it preserves Pearson only up to rounding. Affine is reversible if two real values are known —
a weaker mode when exact correlations are required. Dates/timestamps shift in days/seconds; NaN/Inf pass through. For
example:

```yaml
min_confidence: 0.25
sensitivity:
  direct_identifier: {action: substitute}
  quasi_identifier: {action: substitute}
  secret: {action: substitute}
  free_text: {action: substitute}
pii_class:
  postal_code:
    action: generalize
    parameters: {prefix_length: 3}
columns:
  customers.notes: {action: suppress}
  customers.unclassified_contact: {action: substitute, pii_class: email}
```

A fully-qualified column rule also applies when detection found no semantic class. For `substitute`, an optional
`pii_class` selects class-specific formatting. Without it, substitution uses a generic opaque keyed surrogate while
preserving numeric, decimal, date, and timestamp types. This behavior also applies to nested fields. Generic boolean
substitution is rejected because two values cannot be replaced injectively while preserving the boolean type; choose
`suppress` instead. Generic integer and decimal surrogates do not preserve the original values' magnitudes. Generic
floating-point substitution supports only finite values; NaN and positive or negative infinity are rejected with a
column-specific error.

The same file can be passed to `dbldatagen-profile profile --policy policy.yaml`. At profile time, policy rules may
only remove or coarsen emitted information. They cannot weaken the spec 0.2.0 floor for direct identifiers and
secrets; a conflicting `keep` or `perturb` rule on those floors is rejected. Profile-time `generalize` and `drop`
strip sensitive statistics just like `suppress`; they do not change the source schema or calculate generalized
statistics. `perturb` is substitution-time only: at profile time it behaves like `keep` for statistics (computed from
the data given). Profiling the original data is preferred; profiling already-perturbed output yields attenuated
correlations.

JSON policy files always work. YAML policy files and `pii policy --default` require the optional
`dbldatagen-profiler[yaml]` extra.

Format preservation also preserves value length, so length remains visible. HMAC substitution of low-entropy values
such as SSNs and phone numbers is safe only while the key remains secret: keep the key under restricted custody and
rotate it when access changes. The CLI requires a key of at least 32 bytes in a file unreadable by group or other
users unless `--allow-insecure-key-file` is explicitly supplied. Names and street addresses embedded in free text are
not currently detected or replaced; validator-shaped spans such as emails, phones, cards, IDs, and IP addresses are.

### Differential privacy mode

`privacy.mode = "dp"` (rsi-0031) makes the whole profile `(epsilon, delta)`-differentially private for one privacy
unit, so data sampled from it is too (post-processing). `epsilon` and `delta` are required; there is no default
budget yet. With the mode off (the default), profiles are byte-identical to the build without it.

```python
from dbldatagen_profiler.engines.spark import profile_tables
from dbldatagen_profiler.model import PrivacyPolicy

privacy = PrivacyPolicy(mode="dp", epsilon=4.0, delta=1e-6)
profile = profile_tables({"customers": customers, "orders": orders}, privacy=privacy)
```

**Privacy unit.** By default one row of each table. `unit_columns` names a column per table whose value is the unit
(for example `[{"table": "customers", "column": "customer_id"}, {"table": "orders", "column": "customer_id"}]`);
tables that name one share the unit, and
`max_rows_per_unit` bounds the rows a unit contributes to each of them. An entry may carry its own
`max_rows_per_unit` (for example 1 for `customers` and 100 for `orders`); the top-level value is the default and is
required unless every entry sets one. Caps are public choices made before looking at the data, never derived from
the observed fan-out. Each statistic's sensitivity uses the cap of the table it reads, and a relationship's uses
both tables' caps (`m_parent + m_child` for orphans, `m_parent + sqrt(2) * m_child` for fan-out, when they share the
unit). Every release is charged to the same accountant, so the guarantee for one unit across all tables is still
the run's `(epsilon, delta)`. Extra rows are dropped
before any statistic is computed, keeping the rows with the lowest `xxhash64` of the row (ties broken by the row's
JSON), so the choice depends only on that unit's rows. Rows with a null unit value are single-row units. Unit columns
publish no literals.

**Accounting.** One zCDP accountant per run converts `(epsilon, delta)` to a budget `rho` (Bun and Steinke 2016),
splits it across statistic families, and gives every release discrete Gaussian noise with
`sigma = sensitivity / sqrt(2 * rho_release)` (at least 2). Half of `delta` is reserved for partition selection and
shared by an upper bound on the selection releases, planned from the schema and policy; the other half converts
`rho` to epsilon. Each family's budget is fixed before the family runs, and no statistic spends more than its share,
so the guarantee is the requested `(epsilon, delta)` in the worst case. `privacy.accounting` records that guarantee
(`epsilon`, `delta`), `rho`, each family's weight and `rho`, the unit of every table, every release with its table,
mechanism, sensitivity, `sigma`, `rho`, and selection `delta`, and the statistic kinds dp mode omits.
`privacy.accounting.realized` is a diagnostic of what one run happened to spend: later releases can depend on noisy
outputs (a histogram stage is skipped when nothing survives the noise), so it is not a guarantee. Strict validation
checks the record's internal consistency against the policy and the mechanism table (`DP_MECHANISMS` in
`dbldatagen_profiler.model.profile`); it cannot check that the producer actually added the noise.

Default family weights (renormalised over the families a run has; set `privacy.budget_weights`, a list of `{family, weight}`, to change them):

| Family | Weight | Releases (sensitivity; `m` = rows per unit in the table) |
|---|---|---|
| `counts` | 0.20 | row count, null count, boolean true count, distinct count (`m`); repetition buckets on a fixed 1, 2, 3-4, ... grid (`sqrt(2) m`) |
| `distributions` | 0.35 | numeric and temporal values, and string and collection lengths: a fixed octave histogram for a DP range, a histogram over it for the support, and one over the support (unit bins for narrow integers, published as a histogram) for quantiles, min, max, mean, and stddev (`m` each, shares 1:1:2; lengths weigh half as much as values). The last two have about 8 sigma noisy rows per bin, at most 128 |
| `top_values` | 0.20 | DP partition selection over string values, then their noisy counts (`m`; a unit touches at most `m` keys with at most `m` rows) |
| `patterns` | 0.10 | DP partition selection over fine shape keys of the rows outside the selected top values, and over `domain@shape` keys of email values (`m`) |
| `dependencies` | 0.10 | Pearson from noisy sums of values clipped to the DP range (`1024 sqrt(6) m` in units of 1/1024); Cramér's V and pair cells from a noisy table over the selected values plus `other` and null (`m`); temporal pairs from paired and ordered counts and a fixed lag grid (`sqrt(3) m`) |
| `relationships` | 0.05 | per FK to a DP key: orphan key count (`m_parent + m_child` with a shared unit, else the larger) and fan-out histogram (`m_parent + sqrt(2) m_child`, else the larger of `m_parent` and `sqrt(2) m_child`) |

Partition selection publishes a key only when its noisy count exceeds `min_count - 1 + m + sigma * sqrt(2 ln(m /
delta_release))`, where keys with fewer than `min_count = ceil(sigma)` rows are dropped before noise; a key one unit
brings into existence is published with probability at most `delta_release` (Gaussian thresholding, Wilson et al.
2020). Keys are DP keys: key-named columns whose noisy null count is near 0 and noisy distinct count near the noisy
row count, decided from the counts without extra budget. Min and max are never exact: they are the outer edges of the
noisy histograms.

**Not applied in dp mode.** k-thinning of quantiles and histograms, the 90% top-value coverage rule and the
distinct-count cap, the wide-level linkage guards, the pattern language floor and short-code check, and the pair-cell
grid rules. DP replaces them; the model skips its `min_value_count` checks for dp profiles. **Still applied.** No
literals for direct identifiers, secrets, free text, or PII-policy columns; no key, foreign-key, or unit-column
literals, and their patterns are literal-free without email domains; `extremes` and `enumerations` suppression.

**Classification.** dp mode never reads data to decide what to publish. Columns are classified from their names
(the detector's name hints, at confidence 1) and the explicit PII policy only; sample-based detection and the
`pii_precision` heuristics are off. So an empty column and the same column with one email row get the same
classification, eligibility, and budget split; only charged DP outputs (noisy counts, keys, ranges, selected values)
shape later releases. A sensitive column whose name gives no hint is not protected unless the PII policy names it,
so list such columns in `columns` rules.

**Omitted in dp mode** (listed in `privacy.accounting.omitted`): numeric `top_values`, text
composition (`text_composition`), relationship conditioning, quasi-identifier sets, composite keys, nested child
statistics (children carry their schema only), the coarse pattern level, sample-based PII detection, and the
`pii_precision` heuristics.

**Noise key.** Noise comes from HMAC-SHA256 streams of a secret key, `os.urandom(32)` by default. Pass
`profile_tables(..., dp_key=key)` (at least 32 bytes) to reproduce a profile of the same data; the key is never
written to it. Never reuse a key across different datasets or different runs you publish: the same key draws the
same noise, and comparing two profiles with shared noise cancels it, which breaks the guarantee. The streaming engine
rejects dp mode.

### Versioning

`spec_version` follows `major.minor.patch`, and the major version is fixed by the JSON Schema (`^0\.` for this
release):

- **patch**: documentation or clarification only; no change to the schema.
- **minor**: adds optional fields. Readers ignore fields they do not know, and the JSON Schema accepts them, so older
  readers keep working with newer minor versions.
- **major**: any other change, including new enum values or constraint kinds. A reader rejects a profile whose major
  version differs from its own.

Before 1.0 the major version stays at 0, so a minor bump may also narrow the spec, for example by turning a string
field into an enum. Profiles the profiler wrote under an earlier minor version still load.

Spec changes:

- **0.11.0**: adds the dp-mode privacy fields (`mode`, `epsilon`, `delta`, `unit_columns` with optional per-table
  `max_rows_per_unit`, `max_rows_per_unit`, `budget_weights`, and `accounting`). Only dp profiles use 0.11.0; other profiles keep their earlier versions.
- **0.3.0**: `semantic.evidence[].method` is the `EvidenceMethod` enum instead of a free string. Every method earlier
  profilers wrote is in the enum, so their profiles still load; an unknown method is rejected.
- **0.2.0**: adds `semantic` and table quasi-identifier sets.

Producers should validate their output strictly, which rejects any field the spec does not define:

```bash
uv run --package dbldatagen-profiler dbldatagen-profile validate --strict profile.json
```

In Python, use `dbldatagen_profiler.model.load_profile(text, strict=True)`.

Feature `text_composition` (spec 0.10) adds `string.composition` on top-level free-text columns.
It contains fixed-grid histograms of per-value letter, decimal-digit, whitespace, punctuation/other,
and uppercase shares, plus value lengths, token lengths and tokens per value (tokens are non-whitespace runs).
Every interval has numeric `lower`, `upper`, `count`, and `support` fields. Intervals are half-open,
except the last share interval includes 1. Token counts count occurrences; support counts source
values, conservatively bounded when bins merge. Adjacent bins merge until support reaches
`privacy.min_value_count`; tiny columns and unsupported token distributions are omitted. Outer bounds come from public grid cells supported by at least k source values. Values beyond
these bounds are folded into the outer bins; `lower_support` and `upper_support` record the raw
source-value support of the boundary cells. Composition is omitted when extremes are suppressed,
when PII policy suppresses or drops the column, or when an identifier name hint is present. No words or observed characters are published.
Profiles without the new field retain spec 0.9 and their existing output bytes.
