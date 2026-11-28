"""The price picker on the front page and docs/example-10b-pages.md come from one cost model."""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_the_front_page_prices_are_the_cost_models():
    sys.path.insert(0, str(ROOT / "tools"))
    import cost_model
    page = (ROOT / "site" / "index.html").read_text()
    shown = json.loads(re.search(r"/\*prices\*/(.*?)/\*end prices\*/", page, re.S).group(1))
    assert shown == json.loads(json.dumps(cost_model.data()))


def test_the_10b_example_quotes_the_cost_models_default():
    sys.path.insert(0, str(ROOT / "tools"))
    import cost_model
    d = cost_model.plan(**cost_model.DEFAULT)
    doc = (ROOT / "docs" / "example-10b-pages.md").read_text()
    assert cost_model.usd(d["a_month"]) in doc and cost_model.usd(d["in_all"]) in doc
