# LakeGen on OrQA questions: what goes wrong after the right tables are selected

Audit of 2026-11-20 over the `orqa_arm1` (gpt-oss-20b) and `orqa_arm2` (qwen3) grid runs
(`/data/bilel/lakegen/jobs/orqa_arm{1,2}`; portals valencia, paris, bologna, uk; nyc not run yet).
It covers only the runs whose selected tables include **every** gold table, so retrieval and
selection are out of the picture: what is left is the coder and the scorer.

- 21,587 runs; 9,678 arm1 and 11,909 arm2. All five retrieval modes, 2,996 questions.
- 20,290 of them produced an answer; 1,297 did not.

Each answer was compared with OrQA's `reference_result` by value. The comparison ignores column
names and shape and needs every reference row. Integers must be equal; non-integers may differ by
at most 0.0051 absolute or 1e-4 relative.

## 1. The headline

| | arm1 | arm2 | both |
|---|---|---|---|
| right-table runs | 9,678 | 11,909 | 21,587 |
| answer equals OrQA's reference (value comparison) | 5,976 (61.7%) | 8,213 (69.0%) | 14,189 |
| scored correct by LakeGen | 2,818 (29.1%) | 3,043 (25.6%) | 5,861 |

LakeGen rejects **8,342 answers whose value equals the reference**. The model ranking even flips:
by value arm2 is ahead, by LakeGen's score arm1 is.

Per expected type, value matches vs scored correct:

| type | value matches | LakeGen correct |
|---|---|---|
| number | 5,548 | 2,788 |
| table | 3,665 | 2,980 |
| text | 3,355 | **37** |
| list | 1,609 | **54** |

Text and list answers are effectively never scored correct.

## 2. Scorer problems (LakeGen's own fault, fixable in code)

### 2.1 The semantic judge's verdict is downgraded when the run used the gold table (biggest lever)

`src/lakegen/pipeline/evaluation/semantic_judge.py:497`: `alternative_proof_required` is true
whenever the deterministic evaluation has no `representation_equivalent_match`. Then
`_judged_disposition` (`:366`) downgrades `alternative_correct` to `indeterminate` unless the judge
also supplied an *alternative-source proof*: another table, a scope difference and a causal
explanation. Here the run used the gold table and returned the gold value, so no such proof
exists.

- **3,783 value-correct runs**: the judge requested `alternative_correct` with every requirement
  verified, and the run was stored as indeterminate.
- Example: `4121db7a`, `0e8cb640`, `efbaa0c4`, `9716d880`. The judge's own rationale says "the
  value matches the gold standard", followed by "Downgraded: alternative-source proof is incomplete."
- Fix: require the alternative-source proof only when the selected tables differ from the gold
  tables, or when `lenient_result_match` is false.

### 2.2 Strict shape checks

7,637 of the 8,342 fail only on `result_type_mismatch`. The value is right and the container differs:

- **number** (`code.py:601`): `type_match = scalar_shaped`, and `_single_value` (`:160`) unwraps
  only a one-key dict or a one-item list. Example: `{"varco": 48, ..., "totale_passaggi": 104}` for
  `104` is rejected.
- **text**: there is no deterministic path (`_evaluate_code_result_strict` supports number, table
  and list only), so every text answer goes to the judge and then hits 2.1. Example: `380d5469`,
  `{"zona": "CORTICELLA", "turnout": 0.58}` for `"CORTICELLA"`.
- **list** (`code.py:857-858`): `strict_schema_match` needs the answer to have exactly the
  reference's columns. A top-3 answered as `[{"zona": ..., "diff": ...}]` for `["SAN RUFFILLO", ...]`
  is rejected, because the count column is extra.
- **table** (`code.py:901`): `strict_schema_match = len(expected_columns) == len(actual_columns)`,
  so any extra column fails. 455 value-correct runs have the same rows and order and fail only on
  this check or on the column alias map (examples `680c38a3`, `cd8e1c70`, `226d4734`).

LakeGen's own `lenient_result_match` diagnostic (`code.py:446`) is **true on 5,825 of the 8,342**,
so LakeGen already knows these answers contain the reference. It is just not used.

### 2.3 Order required because of "top"/"highest"

`_ORDER_WORDS` (`code.py:16-18`) includes `top|highest|lowest`, so a description such as "the month
... that had the highest average, one row per sensor" makes row order mandatory.

- 77 value-correct runs fail only on this check (examples `6a6f19fb`, `93043603`, `cc516644`).
- Another 147 fail order where the description really says sorted, ordered, ascending or
  descending. Those are fair failures of the coder.

### 2.4 The stored result is cut

`extract_evaluation_payload` (`code.py:53`) keeps the first 5 items of any list longer than 10 in
`raw_result`, and the full value is not stored anywhere else. That affected 534 right-table runs:
to re-score them offline their final scripts had to be re-executed (all 534 reproduced the stored
first 5 items). Store the full structured value, or at least a hash plus the row count.

## 3. Coder problems (LakeGen's fault, model-side)

**No answer: 1,297 runs**, with arm2 failing more than arm1 here (822 vs 475):
- 974 execution errors;
- 170 structured-output errors (marker missing or invalid JSON);
- 100 runs where the coder issued `REJECT_TABLES` although the gold tables were selected.

**Wrong answers.** In questions where at least one run reproduces the reference, arm1 fails 59%
of its runs and arm2 37%; the retrieval mode makes no difference (45-50%). A read of 30 failing
runs found 14 real coder errors:
- a missing filter (`25bd2123`: counts every row, not `EMERG_TYPE == "FCP"`; `205be633`: ignores
  "side");
- a filter on the wrong column (`672d62ec`);
- per-sensor values instead of the asked combined value (`bad3fea0`);
- per-section maxima instead of per-candidate sums (`fe067d60`);
- grouping by the wrong column (`e1245d13`);
- `value_counts().reset_index()` renamed so the labels are lost (`c6f0f6c0`, a pandas-3 API change);
- summing a percentage column as if it were voters (`685ce853`).

Eight more of the 30 were the right answer in a shape that neither scorer accepts: a transposed
row, `"Febrero"` for month 2, `11` for `"November"`, a sign convention.

The no-match review (40 questions, scaled to all 520 where no run matches) estimates about 51
questions with a genuine LakeGen error and about 235 where the answer is equivalent but in a
different shape.

## 4. Not LakeGen's fault: OrQA references

The same audit estimates about **157 OrQA questions with a wrong reference**, plus about 80 that
are ambiguous. Examples: `ed08bd97` (the reference is `max()` over a string, `"t"`), the bologna
referendum-2025 references dropping real sections 9001-9009, and TPER stops counted as stop-line
rows (4,183 vs 1,308 stops). These are being fixed on the OrQA side. Until then, exclude or flag
them before quoting LakeGen accuracy on OrQA questions; a list will come with the OrQA fix.

## 5. Fixes, in order of effect

1. Skip the alternative-source proof when the run used the gold tables or `lenient_result_match`
   is true (section 2.1, ~3.8k runs).
2. Accept a value that equals the reference inside a dict or a one-row table for number and text,
   and allow extra columns for list and table; keep the strict flag as a separate metric
   (section 2.2, ~4k more runs).
3. Require order only for explicit sort words, or from the evaluation contract (section 2.3).
4. Store the full structured result (section 2.4).
5. Then look at the 1,297 no-answer runs, starting with the 974 execution errors.

## Data

`/data/bilel/orqa/runs/lakegen_eval/right_table_audit/`:
- `runs.csv`: one row per right-table run, with the value verdict next to LakeGen's semantic
  verdict, error category, the judge's requested disposition and `lenient_result_match`.
- `questions.csv`: per question, answering vs matching runs and the category (all_match,
  some_match, none:*).
- `no_match_dossiers/`: OrQA's code and result next to the main LakeGen answers and their code,
  one file per question where no run matches.
- `no_match_review_sample.tsv`: the 40 reviewed no-match questions with verdicts.
- `sm_sample*.txt`: the 30 reviewed failing runs from questions where some runs match.
- `scripts/`: the comparator (`compare.py`) and the pipeline that rebuilds everything from the
  job files (`collect.py` -> `run_cmp.py` -> `merge_rerun.py` -> `recompute.py` -> `consensus.py`
  -> `dossier.py`).

## 6. Update 2026-11-23

### 6.1 Tied references: alternatives are now accepted (uncommitted)

About 4% of OrQA's references (136 questions) keep one of several equally correct answers: the
ranking cut falls between tied rows ("the three forums with the most districts" when places
2-4 all have 14). Every such answer is now stored and accepted.

- **Scorer.** `evaluate_code_result(..., reference_alternatives=...)` compares the result with
  the reference and with each alternative, and keeps the best comparison (exact, then
  representation-equivalent, then lenient). New fields: `matched_reference` (`"reference"` or
  `"alternative_<i>"`) and `reference_alternative_count`.
  - The alternatives come from `SOURCE_REFERENCE_ALTERNATIVES` via `EvaluationContext`,
    `CodeAttemptEvaluator` and the engine.
  - The semantic judge is shown the reference that matched (`matched_reference()` in
    `stages.py`).
  - Three new tests in `tests/pipeline/evaluation/test_code_evaluation.py`. Three golden
    service snapshots were re-recorded; they gain only the two new fields.
  - `scripts/check.sh`: lint clean, 1,169 passed, all 1,073 baseline tests ran.
- **Benchmark files.** `experiments/orqa_benchmark/reference_alternatives.py` runs each
  reference the way LakeGen's reference runner does, with OrQA's tie watch on
  (`orqa/agent/validators/ties.py`), and re-runs it once per way of filling the tied places.
  - It adds `reference_alternatives` (only when there are some) and `reference_ties` to each
    case.
  - When there are more than 20 ways, no alternatives are stored and the case gets
    `reference_ties_unbounded: true`: the reference is one arbitrary pick among many.
  - `step2_benchmarks.py` now calls it for every portal.
  - The existing grid is backfilled to
    `/data/bilel/orqa/runs/lakegen_eval/benchmark/grid_with_alternatives/`; the live grid is
    untouched.

### 6.2 A plain-list reference cannot be scored at all

`evaluate_code_result(expected_result_type="list", reference_result=["a", "b"],
actual_result=["a", "b"])` returns `applicable: False` ("reference_result is empty or not
record-shaped"), and `lenient_result_match` is false too. About 250 OrQA references are plain
lists of names, so they reach only the semantic judge, which explains why so few list answers
are scored correct (section 1). The strict path needs a list-of-values reading (items compared
as one column), ahead of the fixes in section 5.

**Fixed (uncommitted).** `_records` in `code.py` now reads a list of plain values as one
column, named `__lakegen_list_item__` so that it cannot take a result's own `value` or `item`
column by name. The strict, lenient and alternative-reference comparisons all go through it.
Three new tests; `scripts/check.sh` is clean (1,172 passed, all 1,073 baseline tests ran).

- 312 of the grid's 3,473 questions have a plain-list reference: 1,560 runs per arm, none ever
  scored correct.
- Re-scored offline from the stored answers in `orqa_arm{1,2}_final`: lenient match on **822**
  (arm1) and **960** (arm2) of them; representation-equivalent on 763 and 890; exact on only 9
  and 1, because most answers add a count column (section 2.2).
- The 130 lenient-only runs differ by tied items in another order or by letter case. A sample
  of the still-unmatched runs shows real errors (a wrong third item, month names for numbers).
- Not covered: 2 UK references that are lists of lists (`e11aa245`, `4876d355`).

### 6.3 A large result stalls the scorer (fixed 2026-11-24, uncommitted)

The strict and lenient comparisons paired each reference row (or value) with the first
unmatched result row equal to it, comparing row by row: the cost is the product of the two
row counts. TARGET's `bird_406` has 278,230 reference rows; four Qwen jobs of the TARGET run
spent 9–12 hours scoring it, still unfinished, and their busy threads halved the other jobs'
pace. 14 TARGET references have 20,000 rows or more.

**Fix.** `code.py` gives each value a key (null, text or one number) when no two distinct
numbers of the column lie within its tolerance; equal keys then mean equal values, and the
pairing runs through dictionaries in linear time with the same pairs as before (`_row_keys`).
Columns without such keys are still compared pair by pair up to 5 million comparisons; past
that, numbers are rounded to the tolerance's digits and the evaluation carries
`approximate_matching: true`. bird_406-sized results now score in about 2 seconds.

- Checked against the previous scorer on 60,000 random small cases (ints, near-equal floats,
  percentages, text in mixed case, nulls, NaN, booleans; shuffled, renamed, edited rows):
  identical evaluations, field by field, `cell_accuracy` included.
- Three new tests; `scripts/check.sh` clean (1,210 passed, all 1,073 baseline tests ran).
- Both batch APIs were restarted on 2026-11-24 15:27 to load it; their jobs resumed from the
  last saved answer. The APIs also loaded the other uncommitted changes since 19 Nov, which
  affect scoring and webapp display only.
