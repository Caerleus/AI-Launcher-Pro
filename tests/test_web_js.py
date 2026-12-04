"""The node page's script is one inline block with no build step: at least check that it parses, so a typo does not reach a node."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parent.parent / "src" / "ainode" / "web" / "index.html"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_inline_script_of_the_page_parses(tmp_path):
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S)
    assert scripts, "the page has no inline script"
    for n, code in enumerate(scripts):
        f = tmp_path / f"page{n}.js"
        f.write_text(code, encoding="utf-8")
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
