# Changes

## 2026-07-18 - P1 - Observe the no-network suite gating, not just existing

- Summary: `make check` proved the pytest suite existed but never that it still
  gated. Every constraint on the suite was a substring pin over source text, and
  the one mutation harness ran only the static baseline against its mutants, so
  nothing observed pytest rejecting a defect.
- Files: added `scripts/test-suite-gating.py`, wired it into the Makefile `test`
  target and the byte-exact `EXPECTED_MAKEFILE` pin, pinned its mutations and
  diagnostics, added a closed-world pytest-configuration check, and recorded the
  plan.
- Tests: three planted defects each pass the static baseline at exit 0 while
  failing pytest, proving only a live assertion rejects them; the harness rejects
  a hostile `conftest.py` outcome-discarding neuter, a `pytest.ini` deselect, and
  an in-test `pytest.raises` rebind, all of which previously passed `make check`
  at exit 0 with a real defect shipping; 222 tests pass on the clean tree with
  the exact Python 3.12 test lock.
- Findings: a root `conftest.py` whose `pytest_runtest_call` hookwrapper discards
  outcomes reported the same `222 passed` as the clean tree while cache
  validation was removed entirely, and `make check` exited 0. Pinning test names
  and assertion literals pins the appearance of verification; only a planted
  defect that requires the suite to fail detects a suite that asserts nothing.
- Blockers: none.
- Next action: none; the live control runs in the existing `make check` path.

## 2026-06-26 14:58 PDT - P1 - Bind clustering cache file ownership

- Summary: rejected symbolic-link, hard-link, and path-swap aliases when
  loading the writable clustering cache, and prevented pre-created temporary
  aliases from redirecting cache writes outside the intended path.
- Files: tightened `utils/embedding_cache.py`, expanded focused cache tests,
  strengthened the static baseline, and documented the cache ownership model.
- Tests: nine focused cache tests passed after three regressions first failed;
  the exact Python 3.12 test lock passed all 222 tests, six hostile mutations,
  build compilation, three Make authority tests, root and external `make check`,
  strict Git validation, generated-artifact checks, and secret/conflict scans.
- Findings: strict JSON validation did not protect filesystem identity because
  `Path.read_text()` followed aliases and `Path.write_text()` followed a
  pre-existing `.tmp` symlink.
- Blockers: Codex review may remain unavailable because prior attempts return
  HTTP 401; skip after one attempt if unchanged.
- Next action: open the focused PR, attempt Codex review once, and merge only an
  exact hosted-green head.

## Unreleased

- Raised the application lock to `gitpython==3.1.58` from 3.1.50, clearing
  GHSA-3f7w-8rr8-f37f (high; unguarded git option forwarding in
  `IndexFile.checkout()` and `TagReference.create()` enabling arbitrary file
  overwrite and arbitrary file read) along with eleven further advisories that
  affected 3.1.50. Added an explicit reviewed resolver floor in
  `requirements.in` because Streamlit's `gitpython<4,>=3.0.7` range would
  otherwise let regeneration resolve back to an affected release.
- Cleared the remaining audited advisories by raising both locks to
  `aiohttp==3.14.3` and the application lock to `pillow==12.3.0` and
  `setuptools==83.0.0`, each as an explicit reviewed resolver floor. `make
  audit` now reports no known vulnerabilities on either lock, down from
  thirty-five findings across four packages.
- Made absolute Makefile verification safe for spaces and apostrophes,
  ignored caller-provided `ROOT` values, and rejected command-line or
  environment `MAKEFILE_LIST` injection before workshop gates run.
- Added root-policy regression coverage for every public Make target.
- Hardened text-search crawling against server-side request forgery by
  rejecting non-HTTP(S), credentialed, and IANA non-global targets under a
  Python-version-independent globally routable policy; pinning direct numeric
  sockets while preserving HTTPS SNI and certificate checks; structurally
  avoiding ambient proxies and `.netrc`; and revalidating every bounded
  redirect destination.
- Bounded crawler DNS, connect, read, and total time; URL and redirect count;
  wire and decoded response bytes; incremental gzip/deflate expansion; and
  aggregate multi-URL work. Redirect headers are handled before any body read,
  and responses and connections close on every success or failure path.
- Enforced the remaining wall-clock deadline while parsing HTTP status lines
  and headers, aborting slow trickle connections instead of waiting for header
  parsing to finish before noticing an expired total budget.
- Verified that the connected socket peer exactly matches the DNS-validated
  address, rejected non-DNS IDN labels, required HTML/XHTML media types before
  reading successful bodies, and closed header responses that arrive after a
  deadline instead of leaving stale parser results open.
- Recorded that CodeQL alert #8 was historically dismissed against the earlier
  request-URL sink; fresh exact-head analysis, rather than that dismissal, is
  required for the replacement transport.
- Replaced the duplicated tutorial request example with the shared guarded
  crawler and added regression coverage for private DNS answers, pinned
  requests, redirect pivots, and redirect limits.

## 2026-06-17

- Added public-PyPI artifact hashes to both universal Python locks and required
  hash verification for application, test, CI, and container installation.

## 2026-06-16

- Made exact-lock vulnerability audits independent of package builds while
  retaining the separate full application install and compatibility smoke.
- Added safe JSON embedding fixtures across the shared nearest-neighbor loader,
  step-4 demo, container build, and tracked test data, removing hidden remote
  pickle download and executable deserialization paths.
- Corrected the displayed fine-tuning retry example to retry only legacy SDK
  rate limits and re-raise the final attempt instead of masking other failures.
- Added an explicit Starlette resolver floor so fresh lock generation preserves
  the reviewed 1.3.1 application security pin from public PyPI regardless of
  caller index configuration.
- Added a customer-industry recommendation tie break so equal top scores prefer
  the matched customer's own product-backed industry over mapping order.
- Updated both generated Python locks to `aiohttp==3.14.1` after the 3.14.0
  release acquired eight published security advisories.
- Updated the application lock to `starlette==1.3.1` after the 1.2.1 release
  acquired two published request-processing advisories.
- Updated both generated locks to `langsmith==0.8.18` and the verification
  lock to `msgpack==1.2.1` after new advisories affected the prior pins.

## 2026-06-15

- Fixed Recommendations to select the nearest industry from the selected
  customer's embedding instead of the first JSON key, with a safe no-product
  fallback.
- Made Recommendations fall back to the nearest product-backed industry when
  the customer's own industry has no configured catalog entry.
- Filtered malformed and blank catalog members before product recommendation.
- Ignored malformed customer-list members during recommendation lookup.
- Required a nonempty string customer industry before recommendation embedding
  lookup.
- Added recommendation container validation for malformed top-level customer,
  embedding, and product collections.
- Skipped invalid recommendation embedding pairs while preserving valid scores.
- Kept recommendation charts usable when invalid embedding pairs leave sparse
  similarity scores.

## 2026-06-14

- Added strict validation for cached and API embedding payloads so malformed,
  non-finite, or dimensionally inconsistent vectors fail before retrieval or
  cache writes, without turning an invalid cache into a paid API fallback.

## 2026-06-13

- Made build, test, static, runtime, smoke, lock, audit, and run tooling resolve
  from the checkout for absolute Makefile invocations.
- Replaced the writable clustering pickle with a strict UTF-8 JSON embedding
  cache that accepts only string keys and values.
- Added isolated no-network cache tests and static contracts that prevent
  generated clustering data from returning to executable pickle loading.
- Added a dated OpenAI API compatibility inventory and learner-visible warnings
  for preserved SDK 0.28.1, legacy model, embedding, and fine-tuning examples.

## 2026-06-12

- Added one shared vector-pair validation boundary across cosine, Euclidean,
  and Manhattan helpers.
- Added no-network tests rejecting empty, boolean, string, complex, non-finite,
  and overflowing values while preserving Python and NumPy numeric support.
- Replaced the exported workstation dependency list with reviewed Python 3.12
  direct inputs and generated exact application and test locks.
- Removed unused vulnerable PyTorch, Transformers, SentencePiece, virtualenv,
  and python-dotenv entries; both resulting locks audit with zero findings.
- Moved the runtime text splitter to `langchain-text-splitters` and preserved
  exact token chunk and overlap behavior in no-network tests.
- Added lock regeneration, vulnerability audit, direct-import, and real
  headless Streamlit health gates for both push and pull-request validation.
- Upgraded the Pipfile and container baseline to Python 3.12 while preserving
  the legacy OpenAI lesson API at `openai==0.28.1`.

## 2026-06-08

- Added `make check` with static workshop checks and no-network pytest coverage.
- Fixed the broken test import by testing `utils.generate` directly with a
  fake Streamlit module.
- Removed the `sk-` sidebar default and made the OpenAI token input a password
  field that sets `OPENAI_API_KEY` only in the local process.
- Added safe hashed cache filenames for new text embedding cache writes while
  preserving existing simple cache reads.
- Removed generated `embedding_cache.pkl` from source control and ignored
  future local copies.
- Added crawler request timeouts and HTTP status checks.
- Tightened Docker dependency installation and made the embeddings fixture URL
  configurable.
- Documented generated cache handling and legacy OpenAI SDK assumptions.
- Pinned the legacy OpenAI SDK contract to `openai<1.0` in both dependency
  manifests.
- Added NumPy and pytest compatibility metadata and fixed first-request cost
  accounting.
- Added no-network vector math validation for cosine-similarity dimension and
  zero-vector inputs.
- Capped nearest-neighbor training at the available row count so small
  embedding fixtures can be queried.
- Added no-network validation for empty embedding fixtures before nearest-neighbor
  training.
- Added no-network validation for malformed embedding fixture rows and
  inconsistent embedding dimensions.
- Added no-network metadata text validation for retrieval embedding fixtures.
- Added no-network finite embedding value validation for retrieval fixtures.
- Added `make lint`, `make test`, and a bytecode-free `make build` compile
  gate around the existing no-network pytest and static workshop checks.
- Made `make test` bytecode-free and added a baseline guard against leftover
  Python bytecode.

## 2026-06-10

- Required retrieval fixture embedding values to be real numeric types instead
  of stringified numbers before nearest-neighbor training.
- Added a GitHub Actions workflow that installs the minimal Python 3.10
  no-network test dependencies and runs `make check`.
- Added pinned hosted Linux validation with a minimal Python 3.10 test
  dependency set, `pip check`, and the no-network `make check` gate.
- Added query embedding validation before nearest-neighbor lookup for empty,
  non-numeric, non-finite, boolean, and dimension-mismatched vectors.
