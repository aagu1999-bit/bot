#!/usr/bin/env python3
"""Pre-commit sanity: Python syntax + dashboard JavaScript syntax (needs node)."""
import ast, subprocess, sys, tempfile, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
ok = True
for f in ("bot_engine.py", "server.py", "backtest.py"):
    try:
        ast.parse((root / f).read_text()); print(f"✓ {f}")
    except SyntaxError as e:
        ok = False; print(f"✗ {f}: {e}")
html = (root / "static/index.html").read_text()
js = html[html.index("<script>") + 8: html.rindex("</script>")]
with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as t:
    t.write(js); p = t.name
r = subprocess.run(["node", "--check", p], capture_output=True, text=True)
if r.returncode == 0: print("✓ static/index.html <script>")
else: ok = False; print("✗ dashboard JS:\n" + r.stderr[:800])
sys.exit(0 if ok else 1)
