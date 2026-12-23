# Failure-cue regression fixtures

Real subtitle cues collected while converting the original nine development films
(44 subtitle tracks that had at least one testable production failure).

Files:

- `consensus_cases.jsonl` (531) — Qwen/RapidOCR/nOCR cue triples where the
  production consensus repair changes the Qwen spelling to the expected text.
  Includes every verified repair from the two Sherlock films plus verified
  RapidOCR/nOCR consensus fixes from the other seven films.
- `italic_cases.jsonl` (2,635) — cues whose italics were lost by primary OCR and
  restored from real nOCR word-level tags.
- `format_cases.jsonl` (1,998) — raw Qwen cues that needed production line
  wrapping, dialogue-dash spacing, or semantic line-break cleanup.
- `fallback_cases.jsonl` (2) — invalid OCR outputs recovered through the
  validated nOCR fallback (Pacific Rim Swedish and Finnish).
- `raw_model_outputs.jsonl` (19,421) — saved raw outputs from the supported OCR
  model adapters, used to verify no known wrapper artifacts leak through
  `clean_cue()` (`tests/test_text_cleanup.py`).
- `bitmap_cases.json` + `bitmaps/*.png` (7) — real grayscale VobSub crops:
  - four dense short cues (`HOLMES:`, `Sí.`, `FIN`, `Ekki!`) whose >50% ink
    coverage triggered the old pixel-majority inversion bug; these four are
    included in the 5,170 harvested failure cues (5,166 JSONL text cases + 4
    bitmaps);
  - three additional representative crops (`Castle in the Sky` engine track):
    one two-line dialogue cue (59 px tall), one sparse single-line sentence,
    and one wide cue (530 px) that exercises the no-upscale branch.
- `vobsub/castle_in_the_sky_1986_03_eng_subset.idx` + `.sub` — three real
  VobSub cues from one track, used to test container decoding and cue-subset
  extraction against the matching bitmap fixtures.

Each JSONL line stores compact, self-contained test inputs and expected outputs;
the original MKVs, model weights, and `work/`/`tools/` directories are not
required to run the regression suite. The regression runners are
`tests/test_failure_regressions.py` and `tests/test_text_cleanup.py`.
