# Dependency follow-up

## Pillow 13.0.0 blocks the application audit

`make audit` passes for `requirements-test.txt` and reports
[CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)
for Pillow in `requirements.txt`. The affected ImageMath operations can
crash a process. No workshop code calls ImageMath directly, but both
Streamlit and Matplotlib require Pillow and the required audit still fails.

As of December 22, 2026, PyPI has no fixed release. When one ships, update
`requirements.in` and the reviewed pin in `scripts/check-workshop-baseline.py`,
refresh the security notes, and regenerate `requirements.txt`. Verify
`make lock-check`, `make audit` with no findings, `make check`,
`make runtime-check` and `make smoke`.

## Review LangSmith's JSON dependency before May 31, 2027

Both locks now resolve LangSmith to `meteorjson` on CPython. This addresses
the unpatched `orjson` advisories, but [Trail of Bits only commits to security
maintenance through May 31, 2027](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/).
Before then, confirm continued support or select a LangSmith release with
a maintained serializer in both `.in` files. Regenerate both locks and
verify that `orjson` remains absent and the splitter tests and audits pass.
