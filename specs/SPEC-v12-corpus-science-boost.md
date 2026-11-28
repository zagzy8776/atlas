# SPEC v12 — Corpus science/behaviour boost

Status: DRAFT — run any time the dataset needs a refresh; cheap and safe.
Priority: #4 (data-side, does not block anything).

## Goal

Lift the underfilled domains from the v11 forge: science filled only 26% of
its 18.5M-char budget, behaviour 38% of 13.1M. Target ≥ 90% fill of both
budgets on the next corpus build.

## Cause (from the v11 forge report)

Both domains source from Wikipedia EN parquet filtered by TITLE regex, and
the hit rate per part is low; `--max-wiki-parts` capped how many parts were
scanned.

## Design (ordered, cheapest first)

- A. Raise `--max-wiki-parts` and re-scan. Linear gain, zero code change.
- B. Widen the title regexes: add stems to `SCIENCE_TITLE_RE`
  (`src/build_domain_corpus.py:58`) and its behaviour sibling — e.g.
  astronom|geo|nucle|spectro|particl for science;
  sociolog|anthropolog|linguist|emot|motivat|decis for behaviour.
  Risk: looser precision — the manifest's achieved-mixture report is the
  check.
- C. New sources (defer): arXiv abstracts for physics/quantum (license
  review FIRST — the project keeps a LICENSES.txt discipline); dialog
  corpora for behaviour are licensing-heavy, do not touch casually.

## Non-negotiables

- SAME tokenizer: `checkpoints/tokenizer_domain_v10.bin`, fingerprint
  `4edeab6b4bac90dc`. NEVER retrain the tokenizer for a data refresh — a new
  fingerprint orphans every existing checkpoint (they cannot resume or be
  compared).
- Same pack pipeline (`pack_shard` binary) so the fingerprint gate stays the
  single source of truth.

## Gates

- Manifest reports achieved mixture; require ≥ 90% fill on science and
  behaviour budgets, and the language/code share drops toward the planned
  0.40/0.25 instead of the v11 skew (~85%).
- Token/char totals recorded; shard fingerprint printed and matched.

## Effort / risk

1–2 h wall-clock (mostly downloads). Low risk. Ship as a new dataset
version, not a new dataset id.
