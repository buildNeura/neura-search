"""
Caller-funded perception for /v1/match (dev_api/perception.py).

The property under test is commercial as much as technical: media perception must run on the
CALLER'S model and never on ours. Every path that could quietly spend a server key — a missing
caller_model, a half-specified one, an unknown provider — must fail closed with an actionable
message instead of falling back.

Plus the guards that keep the feature from becoming a liability: SSRF on both the media URL and
the caller-supplied base_url, size caps applied before decode, the 16-facet ceiling shared with
hand-written attributes, and clue parsing that survives models ignoring the JSON contract.

No pytest-asyncio in this repo, so coroutines run through asyncio.run() like any other value.
"""
from __future__ import annotations

import asyncio
import base64
import json

import pytest

from dev_api import perception as P


def run(coro):
    return asyncio.run(coro)


def raises(coro) -> str:
    """Run `coro`, require a PerceptionError, return its message."""
    with pytest.raises(P.PerceptionError) as e:
        run(coro)
    return str(e.value)


def clues_json(texts) -> str:
    return json.dumps({"clues": [{"text": t} for t in texts]})


# ---------------------------------------------------------------- fail closed

def test_no_caller_model_fails_closed(monkeypatch):
    """No inline model and no stored BYOM key => refuse. Never a server-funded fallback."""
    async def _no_byom(_uid):
        return None
    monkeypatch.setattr(P.billing_mod, "first_byom", _no_byom)

    msg = raises(P.resolve_caller_model({}, "user-1")).lower()
    assert "your model" in msg and "your tokens" in msg
    assert "caller_model" in msg              # tells them exactly how to fix it


def test_inline_model_requires_key_and_model():
    for spec in ({"model": "gpt-4o"}, {"api_key": "sk-x"}, {}):
        msg = raises(P.resolve_caller_model({"caller_model": spec}, "user-1"))
        assert "api_key" in msg or "model" in msg


def test_unknown_provider_is_rejected_not_guessed():
    msg = raises(P.resolve_caller_model(
        {"caller_model": {"provider": "not-a-vendor", "model": "m", "api_key": "k"}}, "u"))
    assert "unknown provider" in msg


def test_stored_byom_needs_an_explicit_model(monkeypatch):
    """A stored key names a provider, not a vision model — don't guess one on their bill."""
    async def _byom(_uid):
        return ("openai", "sk-stored")
    monkeypatch.setattr(P.billing_mod, "first_byom", _byom)

    assert "`model` is required" in raises(P.resolve_caller_model({}, "user-1"))

    cm = run(P.resolve_caller_model({"model": "gpt-4o"}, "user-1"))
    assert cm.mode == "byom" and cm.api_key == "sk-stored" and cm.kind == "openai"
    assert cm.audit()["billed_to"] == "caller"


def test_inline_beats_stored(monkeypatch):
    """A caller running several models shouldn't mutate stored settings to switch this one."""
    async def _byom(_uid):
        return ("openai", "sk-stored")
    monkeypatch.setattr(P.billing_mod, "first_byom", _byom)

    cm = run(P.resolve_caller_model(
        {"caller_model": {"provider": "anthropic", "model": "claude", "api_key": "sk-inline"}}, "u"))
    assert cm.mode == "inline" and cm.api_key == "sk-inline" and cm.kind == "anthropic"


def test_audit_block_never_claims_we_paid(monkeypatch):
    async def _no_byom(_uid):
        return None
    monkeypatch.setattr(P.billing_mod, "first_byom", _no_byom)
    cm = run(P.resolve_caller_model(
        {"caller_model": {"provider": "openai", "model": "gpt-4o", "api_key": "k"}}, "u"))
    a = cm.audit()
    assert a["billed_to"] == "caller" and a["model"] == "gpt-4o" and a["mode"] == "inline"


# ---------------------------------------------------------------- SSRF

@pytest.mark.parametrize("base", [
    "http://localhost:8000/v1",
    "http://127.0.0.1/v1",
    "http://169.254.169.254/latest",        # cloud metadata
    "http://qdrant/v1",                     # bare docker service name
    "file:///etc/passwd",
])
def test_caller_base_url_cannot_target_our_network(base):
    """base_url is an outbound target WE dial — it must not become an internal proxy."""
    msg = raises(P.resolve_caller_model(
        {"caller_model": {"base_url": base, "model": "m", "api_key": "k"}}, "u"))
    assert "public http(s)" in msg


@pytest.mark.parametrize("url", [
    "http://localhost/x.jpg", "http://10.0.0.5/x.jpg",
    "http://169.254.169.254/x.jpg", "javascript:alert(1)",
])
def test_media_url_ssrf_blocked(url):
    assert "public http(s) link" in raises(P._load_bytes({"url": url}, 8 * 1024 * 1024))


# ---------------------------------------------------------------- input guards

def test_size_cap_rejects_before_decoding():
    """The pre-check must fire on the ENCODED length — decoding first is the DoS."""
    huge = base64.b64encode(b"\0" * (3 * 1024 * 1024)).decode()
    msg = raises(P._load_bytes({"content_base64": huge, "filename": "big.jpg"}, 1024 * 1024))
    assert "exceeds" in msg


def test_data_url_prefix_is_tolerated():
    raw = base64.b64encode(b"\xff\xd8\xff\xe0jpeg").decode()
    data, name, mime = run(P._load_bytes(
        {"content_base64": f"data:image/jpeg;base64,{raw}", "filename": "m.jpg"}, 1024 * 1024))
    assert data.startswith(b"\xff\xd8") and mime == "image/jpeg" and name == "m.jpg"


def test_item_needs_content_or_url():
    assert "content_base64" in raises(P._load_bytes({"filename": "x.jpg"}, 1024))


def test_unreadable_base64_is_named():
    msg = raises(P._load_bytes({"content_base64": "!!!not base64!!!", "filename": "x.jpg"}, 1024))
    assert "x.jpg" in msg


def test_audio_says_why_not_and_what_to_do():
    msg = raises(P._stills(b"\0\0", "clip.mp3", "audio/mpeg"))
    assert "can't hear" in msg and "transcript" in msg


def test_video_without_the_sidecar_is_honest(monkeypatch):
    """No ffmpeg sidecar => say so. Silently matching on nothing would be worse."""
    from clients import neura_media
    monkeypatch.setattr(neura_media, "available", lambda: False)
    assert "keyframe" in raises(P._stills(b"\0\0", "clip.mp4", "video/mp4"))


def test_video_is_keyframed_into_stills(monkeypatch):
    from clients import neura_media
    monkeypatch.setattr(neura_media, "available", lambda: True)

    async def _frames(_d, _n, count=4, max_edge=900):
        return [b"jpeg1", b"jpeg2", b"jpeg3"], 12.5
    monkeypatch.setattr(neura_media, "frames", _frames)

    stills, shape = run(P._stills(b"\0\0", "clip.mp4", "video/mp4"))
    assert len(stills) == 3 and all(m == "image/jpeg" for _, m in stills)
    assert shape == {"kind": "video", "frames": 3, "duration_seconds": 12.5}


def test_modality_detection():
    assert P._kind_of("a.JPG", "") == "image"
    assert P._kind_of("a.mov", "") == "video"
    assert P._kind_of("noext", "video/webm") == "video"
    assert P._kind_of("a.txt", "text/plain") == "unknown"


# ---------------------------------------------------------------- the prompt

def test_prompt_names_the_kind_but_never_the_identity():
    """The distinction that makes clues searchable without letting the model guess the answer.

    NAME the category ("mango") — every clue is run as its own search and a bare attribute
    matches nothing. Measured on prod: bare visual clues covered 2 of 6; the same clues carrying
    the word "mango" covered 3 of 4 and identified the fruit.

    Do NOT name the identity (variety/brand/model) — that is what the pipeline determines from
    sourced evidence, and a guessed identity would just be rubber-stamped.
    """
    sys = P._SYSTEM.lower()
    assert "general kind" in sys, "the model must be told to name the category"
    assert "do not infer an identity" in sys
    for banned in ("variety", "cultivar", "breed", "brand", "model"):
        assert banned in sys, f"the prompt must rule out guessing a {banned}"

    p = P._prompt("", 5, 1)
    assert "Name the kind of thing in EVERY clue" in p
    assert "never 'oblong shape'" in p, "the prompt must contrast the right and wrong form"


def test_prompt_carries_the_request_text_and_frame_count():
    p = P._prompt("which mango is this", 5, 3)
    assert "which mango is this" in p, "the user's request must reach the perception step"
    assert "3 keyframes" in p, "a video must tell the model how many stills it is seeing"
    assert "at least 5 clues" in p.lower(), "the floor must be stated; a ceiling alone yields one clue"
    assert "keyframes" not in P._prompt("", 4, 1)      # single image: no video framing


def test_output_template_shows_many_clues():
    """The example's SHAPE outweighs the prose.

    With a single-element array in the template — {"clues":[{...}]} — the model returned
    exactly one clue and stopped, whatever the surrounding instructions said. The template
    must therefore show a full list.
    """
    p = P._prompt("", 16, 1)
    assert p.count('"is_text":false') >= 6, "the JSON template must model a multi-clue answer"
    assert p.rstrip().endswith("]}"), "the template must be the last thing the model reads"


def test_prompt_stays_short():
    """Every fix added an emphatic paragraph until the loudest rule crowded out the task.
    Length is a real failure mode here, so it is a tested property."""
    assert len(P._prompt("identify this", 16, 1)) < 1600


# ---------------------------------------------------------------- clue parsing

def test_parse_strict_json():
    got, _ = P._parse_clues('{"clues":[{"text":"deep orange skin"},{"text":"red shoulder blush"}]}', 6)
    assert got == ["deep orange skin", "red shoulder blush"]


def test_parse_fenced_and_prose_wrapped():
    """Models add fences and preambles; the contract shouldn't be that brittle."""
    assert P._parse_clues('```json\n{"clues":[{"text":"smooth skin"}]}\n```', 6)[0] == ["smooth skin"]
    assert P._parse_clues('Sure!\n{"clues":[{"text":"oval shape"}]}\nHope that helps.', 6)[0] == ["oval shape"]


def test_parse_falls_back_to_a_bullet_list():
    assert P._parse_clues("- deep orange skin\n- oval shape\n3. smooth surface", 6)[0] == \
        ["deep orange skin", "oval shape", "smooth surface"]


def test_parse_dedupes_case_insensitively_and_caps():
    assert P._parse_clues(
        '{"clues":[{"text":"Red Blush"},{"text":"red blush"},{"text":"oval"}]}', 6)[0] == ["Red Blush", "oval"]
    assert len(P._parse_clues(clues_json([f"clue {i}" for i in range(20)]), 5)[0]) == 5


def test_parse_accepts_a_bare_array():
    assert P._parse_clues('["oval shape", "red blush"]', 6)[0] == ["oval shape", "red blush"]


def test_parse_recovers_from_a_missing_closing_brace():
    """The real prod failure: Qwen3-VL returned six perfect clues with the final '}' absent.

    json.loads failed, the {.*} regex recovered a still-invalid fragment, and the line-based
    fallback rejected it for being one long line — six good clues discarded and the caller told
    'your model returned no usable clues'. Structural damage must not hide the payload.
    """
    truncated = ('{"clues":[{"text":"Oval shape with smooth surface"},'
                 '{"text":"Yellow-orange skin with red blush patch"},'
                 '{"text":"No visible stem or stem scar"}]')     # <- no closing brace
    assert P._parse_clues(truncated, 6)[0] == [
        "Oval shape with smooth surface",
        "Yellow-orange skin with red blush patch",
        "No visible stem or stem scar",
    ]


def test_parse_survives_truncation_mid_object():
    """max_tokens can cut the reply anywhere; whole clues before the cut must still survive."""
    cut = '{"clues":[{"text":"deep orange skin"},{"text":"oval shape"},{"text":"partial'
    assert P._parse_clues(cut, 6)[0] == ["deep orange skin", "oval shape"]


# ---------------------------------------------------------------- budget + provenance

def _install_fakes(monkeypatch, n_clues):
    async def _model(_args, _uid):
        return P.CallerModel(kind="openai", base_url="https://api.example.com/v1",
                             api_key="k", model="vision-1", mode="inline")

    async def _bytes(_item, _max):
        return b"\xff\xd8data", "photo.jpg", "image/jpeg"

    async def _stills(_data, _name, _mime):
        return [(b"\xff\xd8data", "image/jpeg")], {"kind": "image", "frames": 1}

    async def _call(_cm, _stills, _text, _n):
        return clues_json([f"clue {i}" for i in range(n_clues)]), {"input": 100, "output": 20}

    monkeypatch.setattr(P, "resolve_caller_model", _model)
    monkeypatch.setattr(P, "_load_bytes", _bytes)
    monkeypatch.setattr(P, "_stills", _stills)
    monkeypatch.setattr(P, "_call_model", _call)


def test_derived_clues_respect_the_facet_ceiling(monkeypatch):
    """Hand-written attributes are reserved first; derived clues fill only what's left of 16."""
    _install_fakes(monkeypatch, 20)
    out = run(P.derive_clues({"media": [{"content_base64": "x"}]}, "u",
                             reserved=14, max_total=16, max_mb=8))
    assert len(out["clues"]) == 2
    assert out["perception"]["neura_llm_calls"] == 0
    assert out["perception"]["billed_to"] == "caller"
    assert out["perception"]["tokens"] == {"input": 100, "output": 20}


def test_no_room_left_is_explained(monkeypatch):
    _install_fakes(monkeypatch, 5)
    assert "no room" in raises(P.derive_clues({"media": [{"content_base64": "x"}]}, "u",
                                              reserved=16, max_total=16, max_mb=8))


def test_too_many_media_items():
    msg = raises(P.derive_clues({"media": [{"url": "https://x/a.jpg"}] * 9}, "u",
                                reserved=0, max_total=16, max_mb=8))
    assert "at most 4 media items" in msg


def test_no_media_is_a_no_op():
    assert run(P.derive_clues({}, "u", reserved=0, max_total=16, max_mb=8)) == {}


def test_derived_clues_carry_their_provenance(monkeypatch):
    """Show our work: every clue names the item it came from, so the caller can override it."""
    _install_fakes(monkeypatch, 3)
    out = run(P.derive_clues({"media": [{"content_base64": "x"}]}, "u",
                             reserved=0, max_total=16, max_mb=8))
    assert out["derived"][0]["from_media"] == 0
    assert out["derived"][0]["kind"] == "image"
    assert out["derived"][0]["text"] == out["clues"][0]["text"]
    assert all(c["weight"] == 1.0 for c in out["clues"])
    assert out["perception"]["media"][0]["filename"] == "photo.jpg"


def test_empty_model_output_is_an_error_not_an_empty_match(monkeypatch):
    """Matching on zero clues would return confident nonsense — refuse instead."""
    _install_fakes(monkeypatch, 0)
    assert "no usable clues" in raises(P.derive_clues(
        {"media": [{"content_base64": "x"}]}, "u", reserved=0, max_total=16, max_mb=8))


# ---------------------------------------------------------------- the coverage threshold

def test_exactly_half_the_clues_counts_as_a_match():
    """Half is corroboration (founder, 2026-07-27).

    The guard used to be `top_cov <= 0.5` — strictly more than half — which made the pass mark
    depend on the PARITY of the clue count: 5 clues needed 3 (60%), 6 needed 4 (67%), and an
    exact tie always lost. Live runs abstained on correct identifications at exactly 2/4 and
    3/6 while 3/5 passed on the same entity and the same evidence.
    """
    # Read the source rather than importing retrieval.match — that module pulls the whole
    # retrieval stack (voyageai, qdrant) for what is a one-line source assertion.
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "retrieval" / "match.py").read_text()
    assert "top_cov < 0.5" in src, "the coverage guard must accept an exact half"
    assert "top_cov <= 0.5" not in src, "the strict-majority guard is back — parity artefact returns"


def test_clue_count_is_not_a_scoring_lever():
    """Clues are unlimited up to match's facet ceiling — perception reports what it finds.

    This must never be tuned to dodge a scoring rule: it was briefly 5 to sidestep the
    exact-half abstention, which was a bug in the coverage threshold itself.
    """
    import pathlib
    core = (pathlib.Path(__file__).resolve().parent.parent / "retrieval" / "match.py").read_text()
    ceiling = int(core.split("MAX_ATTRIBUTES = ")[1].split()[0])
    assert P.MAX_CLUES_PER_ITEM == ceiling, "perception should offer the whole facet budget"


def test_perception_prompt_excludes_photo_properties():
    """Each clue becomes a retrieval query, so photo composition is a wasted slot.

    A live run spent 2 of 6 clues on "two fruits positioned side by side" and "white background
    setting" — attributes of the PHOTOGRAPH that no reference source will ever corroborate, and
    which then steered the clue-driven web grow toward photography pages.
    """
    p = P._prompt("what is this", 6, 1)
    assert "Not the photo" in p
    for banned in ("background", "lighting", "framing", "angle"):
        assert banned in p, f"the prompt should rule out {banned}"
    assert "SUBJECT" in P._SYSTEM and "never the photograph" in P._SYSTEM.lower()


def test_match_keeps_one_candidate_per_source():
    """A page is tiled into many nodes; without a collapse the top_k fills with one document.

    Live: 'Sri Lankan Fruits, Nuts, Yams and Vegetables' came back as candidates 1, 3, 4 and 5.
    """
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "retrieval" / "match.py").read_text()
    assert "best_by_doc" in src, "match must collapse tiles of the same document"
    assert "from_tiles" in src, "the collapse must be visible to the caller"
    # Keyed on the URL, because one page can own several source rows after a re-crawl —
    # a live run returned the same URL under two source_ids plus three tiles of a third.
    assert "_doc_key" in src, "the collapse must key on the document, not the source row"


def test_grow_does_not_anchor_to_a_weak_leader():
    """Anchoring grow to a low-coverage leader entrenches the mistake.

    Live: a mango photo led with "Lesser-known Fruit Varieties from Sri Lanka" on 1/7 coverage
    (it matched only the generic "grown in Sri Lanka" clue). Every grow query then became that
    label plus a visual clue, fetched more Sri-Lankan-produce listings, and growth made the
    answer worse instead of better.
    """
    import pathlib
    src = (pathlib.Path(__file__).resolve().parent.parent / "retrieval" / "match.py").read_text()
    assert "top_credible" in src, "grow must only anchor to a credible leader"
    assert 'anchor = (candidates[0].get("label") or "").strip()[:120] if top_credible else ""' in src


def test_prompt_cannot_leak_a_fabricated_label():
    """The text rule must not hand the model a copyable reading.

    Live failure: the prompt said one clue MUST quote legible text and gave the literal example
    'mango with sticker reading "TJC"'. Shown an UNLABELLED mango, the model satisfied "MUST" by
    reproducing the example — so a plain mango came back carrying a TJC sticker it did not have,
    and the identification was fabricated from the prompt rather than the image.
    """
    p = P._prompt("identify this", 6, 1)
    assert "TJC" not in p, "the prompt must not contain a copyable brand string"
    assert "invent no label" in p, "the no-text branch must be explicit"
    # The label clue must ADD to the appearance clues, never replace them — the floor in rule 1
    # is what guarantees that now, so a label can no longer collapse the answer to one clue.
    assert "at least" in p.lower() and "Fewer is a failed reading" in p


def test_text_flags_are_returned_not_stashed_on_the_function():
    """Shared module state would let one image's text flag land on another's clues, and
    perception fans out over media items concurrently."""
    clues, flags = P._parse_clues(
        '{"clues":[{"text":"mango with label reading \'AB1\'","is_text":true},'
        '{"text":"mango with yellow skin","is_text":false}]}', 6)
    assert len(clues) == 2
    assert flags == {"mango with label reading 'ab1'": True}
    assert not hasattr(P._parse_clues, "last_text_flags")
