import subprocess
import sys

from tests.conftest import SAMPLE_DOCS


def test_readme_numbers_match_the_committed_results():
    script = SAMPLE_DOCS.parent / "eval" / "readme_tables.py"
    run = subprocess.run([sys.executable, script, "--check"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
