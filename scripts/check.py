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
# ── reference check: every identifier used in an onclick/onchange/oninput must be defined
import re
handlers = set(re.findall(r'on(?:click|change|input|keydown)="([A-Za-z_$][\w$]*)\(', html))
defined = set(re.findall(r'function\s+([A-Za-z_$][\w$]*)\s*\(', js)) | set(re.findall(r'(?:let|const|var)\s+([A-Za-z_$][\w$]*)', js))
missing = sorted(h for h in handlers if h not in defined and h not in {"if","const","let","event"})
globals_used = {"AUTH_MODE", "LOGIN_REQUIRED", "BT_POLL", "D", "I", "A"}
missing += sorted(g for g in globals_used if g not in defined and re.search(r'\b' + g + r'\b', js))
if missing:
    ok = False; print("✗ dashboard references undefined: " + ", ".join(missing))
else:
    print("✓ dashboard handler/global references")
sys.exit(0 if ok else 1)
