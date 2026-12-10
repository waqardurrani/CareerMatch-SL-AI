import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_js_string_is_inert_inside_script_tag():
    import types, importlib, unittest.mock as m
    # import only the helper without executing the Streamlit page body
    src = (Path(__file__).resolve().parent.parent / "app.py").read_text()
    start = src.index("def _js_string"); end = src.index("def copy_button")
    ns = {"json": json}
    exec(src[start:end], ns)
    evil = '</script><script>alert(1)</script><!-- & \u2028 "quotes" \\ back'
    lit = ns["_js_string"](evil)
    assert "<" not in lit and ">" not in lit and "&" not in lit
    assert json.loads(lit.replace("\\u003c", "<").replace("\\u003e", ">").replace("\\u0026", "&")) == evil
