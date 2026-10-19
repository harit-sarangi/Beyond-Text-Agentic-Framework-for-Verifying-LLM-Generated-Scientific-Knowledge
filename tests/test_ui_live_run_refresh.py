"""The Live run page refreshes itself while a run is active: the auto-refresh (st.fragment with run_every)
must sit on live_view, the function that draws the run. It was once moved onto another function by an
insertion between the decorator and live_view, and the page stopped refreshing (found Oct 19)."""
import ast
import os

PAGE = os.path.join(os.path.dirname(__file__), "..", "ui", "views", "live_run.py")


def _fragment_functions():
    tree = ast.parse(open(PAGE, encoding="utf-8").read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") == "fragment":
                    found[node.name] = [k.arg for k in d.keywords]
    return found


def test_live_view_refreshes_itself():
    frags = _fragment_functions()
    assert "run_every" in frags.get("live_view", []), frags


def test_no_other_function_takes_the_refresh():
    assert [name for name, kw in _fragment_functions().items() if "run_every" in kw] == ["live_view"]
