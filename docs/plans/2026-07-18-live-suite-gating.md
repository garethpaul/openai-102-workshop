# Live Suite Gating

status: completed

## Problem

`make check` proved that the no-network pytest suite *existed*, never that it
still *gated*. Every constraint on the suite in
`scripts/check-workshop-baseline.py` is a substring pin over source text: test
names, assertion literals, and fixture values. `scripts/test-embedding-cache-mutations.py`
plants hostile changes but runs only the static baseline against them, so it
proves the text gate rejects text changes and says nothing about pytest.

Nothing observed pytest executing and rejecting a defect. A suite whose
assertions are neutered keeps every pinned test name and every pinned assertion
literal byte-identical while rejecting nothing, and the repository had no pytest
configuration file, so an added root `conftest.py` was invisible to every check.

Measured against `cb5b198`: a root `conftest.py` whose `pytest_runtest_call`
hookwrapper discards outcomes reported `222 passed` -- the same count as the
clean tree -- while `utils/embedding_cache.py` skipped cache validation
entirely. `make check` exited 0 and the mutation harness printed all six
"Rejected mutation" lines. A `pytest.ini` `addopts` deselect reached the same
result.

## Requirements

1. Observe the pytest suite rejecting real defects, not assert that its source
   text is present.
2. Plant defects the static baseline deliberately cannot see, so the control
   fails only when live assertions stop running.
3. Cover every test file the Makefile's `test` target names.
4. Keep a clean-tree control, so universal failure cannot masquerade as
   detection.
5. Assert the rejecting test by name, so a collection error cannot masquerade as
   detection.
6. Keep pytest collection and assertion configuration closed-world.

## Work Completed

- Added `scripts/test-suite-gating.py`, which copies the tree, plants three
  defects whose pinned literals stay byte-identical, and requires pytest to
  reject each one by name.
- Chose defects that mutate a *use site* while the pinned *definition* stays
  intact: the `_validated_embedding_cache` call in `load_embedding_cache`, the
  `_validate_vector_pair` call in `cosine_similarity`, and the
  `_IPV4_NON_GLOBAL_NETWORKS` use in `_is_globally_reachable`. The static
  baseline passes on all three.
- Wired the harness into the Makefile's `test` target and its byte-exact
  `EXPECTED_MAKEFILE` pin, added it to `REQUIRED`, and pinned its mutation
  names, expected test names, and diagnostics.
- Added a closed-world check rejecting undeclared `conftest.py`, `pytest.ini`,
  `pyproject.toml`, `setup.cfg`, and `tox.ini` at the repository root.

## Verification Completed

- `make check` passed on the clean tree with the full 222-test no-network suite.
- Each of the three planted defects was confirmed to pass the static baseline at
  exit 0 while failing pytest, establishing that only a live assertion rejects
  them.
- The harness rejected the hostile `conftest.py` outcome-discarding neuter and
  the `pytest.ini` deselect neuter, both of which previously passed `make check`
  at exit 0 with a real defect shipping.
- The clean-tree control was confirmed to fail closed when the suite cannot
  pass, and each mutation is required to name its rejecting test.
- Removing the harness from the Makefile was confirmed to fail the byte-exact
  `EXPECTED_MAKEFILE` pin; deleting the harness file was confirmed to fail the
  `REQUIRED` check.
