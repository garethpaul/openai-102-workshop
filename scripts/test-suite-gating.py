#!/usr/bin/env python3
"""Require the no-network pytest suite to execute and gate, not merely exist.

scripts/check-workshop-baseline.py can only prove that source text is present.
It cannot prove that the pytest suite named by the Makefile still evaluates its
assertions: a suite whose assertions have been neutered -- by a hostile root
conftest.py, a pytest configuration file, or any other collection or reporting
hook -- keeps every pinned test name and every pinned assertion literal
byte-identical while rejecting nothing.

A neutered suite cannot fail.  This harness therefore plants defects that the
static baseline deliberately cannot see and requires pytest to reject each one.
The clean-tree control below distinguishes real detection from a suite that
fails universally for unrelated reasons.
"""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


# Each entry is a real defect whose pinned literals stay byte-identical, so the
# static baseline still passes.  Only a live assertion can reject it.  The three
# entries cover every test file the Makefile's test target names, so a neutered
# suite is caught whichever file it hides in.
MUTATIONS = [
    (
        "cache-load-validation",
        "utils/embedding_cache.py",
        "        return _validated_embedding_cache(json.loads(serialized))",
        "        return json.loads(serialized)",
        "test_embedding_cache.py",
        "test_embedding_cache_rejects_malformed_or_invalid_data",
    ),
    (
        "cosine-vector-validation",
        "utils/generate.py",
        "def cosine_similarity(vector1, vector2):\n    _validate_vector_pair(vector1, vector2)\n",
        "def cosine_similarity(vector1, vector2):\n",
        "test_app.py",
        "test_vector_math_rejects_invalid_values",
    ),
    (
        "ipv4-public-address-boundary",
        "utils/crawler.py",
        "        return not any(address in network for network in _IPV4_NON_GLOBAL_NETWORKS)",
        "        return True",
        "test_crawler.py",
        "test_crawler_rejects_every_iana_non_global_special_range",
    ),
]


def copy_repository(destination):
    shutil.copytree(
        ROOT,
        destination,
        ignore=shutil.ignore_patterns(
            ".git",
            ".explore",
            ".pytest_cache",
            "__pycache__",
            "*.pyc",
            "cache",
            "url_cache",
        ),
    )


def run_pytest(repository, test_file):
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", test_file],
        cwd=repository,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )


def main():
    with tempfile.TemporaryDirectory(prefix="openai102-suite-gating-") as temporary:
        seed = Path(temporary) / "seed"
        copy_repository(seed)

        # Clean-tree control: without this, a suite that fails universally --
        # or one that cannot even be collected -- would look like detection.
        for test_file in sorted({mutation[4] for mutation in MUTATIONS}):
            control = run_pytest(seed, test_file)
            if control.returncode != 0:
                raise SystemExit(
                    "unmodified gating fixture must pass pytest for "
                    f"{test_file}:\n{control.stdout}"
                )

        for name, relative_path, original, replacement, test_file, expected_test in MUTATIONS:
            fixture = Path(temporary) / name
            shutil.copytree(seed, fixture)
            path = fixture / relative_path
            contents = path.read_text(encoding="utf-8")
            if contents.count(original) != 1:
                raise SystemExit(f"mutation source must occur exactly once: {name}")
            path.write_text(contents.replace(original, replacement), encoding="utf-8")

            result = run_pytest(fixture, test_file)
            if result.returncode == 0:
                raise SystemExit(
                    f"mutation survived a live assertion: {name}\n{result.stdout}"
                )
            # Assert the diagnostic, not just the exit code: a collection error
            # exits non-zero while testing nothing.
            if expected_test not in result.stdout:
                raise SystemExit(
                    f"mutation {name} must be rejected by {expected_test}, "
                    f"not by an unrelated failure:\n{result.stdout}"
                )
            print(f"Live suite rejected mutation: {name} ({expected_test})")

    print(f"Suite gating tests passed for {len(MUTATIONS)} live-assertion defects.")


if __name__ == "__main__":
    main()
