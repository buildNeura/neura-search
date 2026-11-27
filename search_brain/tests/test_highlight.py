"""Pure-logic unit tests for the extractive answer highlighter (no network/DB)."""
import asyncio
import sys
import types

from retrieval import highlight as H


def _install_fake_embeddings(monkeypatch, *, fail=False, vectors=None):
    """Inject a stand-in clients.embeddings (the real one needs the Voyage SDK).
    fail=True → embeds raise (exercise the lexical fallback). Otherwise embed_documents
    returns the supplied per-sentence vectors and embed_query returns a fixed query vector."""
    mod = types.ModuleType("clients.embeddings")

    async def embed_query(text):
        if fail:
            raise RuntimeError("no embeddings in test")
        return [1.0, 0.0]

    async def embed_documents(texts):
        if fail:
            raise RuntimeError("no embeddings in test")
        return vectors

    mod.embed_query = embed_query
    mod.embed_documents = embed_documents
    monkeypatch.setitem(sys.modules, "clients.embeddings", mod)


def test_split_sentences_basic():
    s = H.split_sentences("Refunds take 5 days. Email us to start. Done!")
    assert s == ["Refunds take 5 days.", "Email us to start.", "Done!"]


def test_split_sentences_single_and_empty():
    assert H.split_sentences("") == []
    assert H.split_sentences("Just one sentence") == ["Just one sentence"]


def test_lexical_scores_picks_overlap():
    sents = ["The sky is blue.", "Refunds are processed within five business days.",
             "Our office is in Berlin."]
    scores = H.lexical_scores("how long do refunds take", sents)
    assert scores[1] == max(scores)  # the refunds sentence wins


def test_clean_quote_strips_markdown_keeps_words():
    s = ("* Proven work experience as a [Medical Office Manager](https://x.com/job) or relevant role\n"
         "* Knowledge of healthcare regulations and **medical law**")
    out = H.clean_quote(s)
    assert "[" not in out and "](" not in out and "**" not in out      # no raw markdown
    assert "Medical Office Manager" in out and "medical law" in out     # words kept verbatim
    assert out.startswith("• ") and "\n" not in out                    # bullets normalised, one line


def test_cosine():
    assert H._cosine([1, 0], [1, 0]) == 1.0
    assert H._cosine([1, 0], [0, 1]) == 0.0
    assert H._cosine([0, 0], [1, 1]) == 0.0  # zero vector → 0, no div error


def test_highlight_single_sentence_returns_full():
    out = asyncio.run(H.highlight("anything", "Only one sentence here"))
    assert out["snippet"] == "Only one sentence here" and out["sentence_idx"] == 0


def test_highlight_empty_text():
    out = asyncio.run(H.highlight("q", ""))
    assert out["snippet"] == "" and out["sentence_idx"] == 0


def test_highlight_extractive_pick_embedded(monkeypatch):
    text = ("Our headquarters is in Berlin. Refunds are processed within five business days. "
            "We are hiring engineers.")
    # 3 sentences → make sentence index 1 (refunds) the closest to the query vector [1,0].
    _install_fake_embeddings(monkeypatch, vectors=[[0.0, 1.0], [1.0, 0.05], [0.0, 1.0]])
    out = asyncio.run(H.highlight("how long do refunds take", text))
    assert "Refunds are processed within five business days" in out["snippet"]
    assert out["sentence_idx"] == 1
    assert len(out["snippet"]) < len(text)  # a highlight, not the whole paragraph


def test_highlight_lexical_fallback(monkeypatch):
    _install_fake_embeddings(monkeypatch, fail=True)
    text = ("Our headquarters is in Berlin. Refunds are processed within five business days "
            "of approval. We are hiring engineers.")
    out = asyncio.run(H.highlight("how long do refunds take", text))
    assert "Refunds are processed within five business days" in out["snippet"]
    assert out["sentence_idx"] == 1


def test_highlight_precomputed_skips_embed():
    # Precomputed (text, vector) pairs + a supplied qvec → step 2 path: no embeddings SDK
    # is imported or called. Sentence index 1 (refunds) is closest to qvec [1,0].
    pairs = [("Our HQ is in Berlin.", [0.0, 1.0]),
             ("Refunds are processed within five business days.", [1.0, 0.05]),
             ("We are hiring engineers.", [0.0, 1.0])]
    out = asyncio.run(H.highlight("how long do refunds take", "full answer text (unused for split)",
                                  qvec=[1.0, 0.0], sentence_vectors=pairs))
    assert "Refunds are processed within five business days" in out["snippet"]
    assert out["sentence_idx"] == 1


def test_highlight_no_overlap_falls_back_to_full(monkeypatch):
    _install_fake_embeddings(monkeypatch, fail=True)
    text = "The sky is blue. Grass is green. Water is wet."
    out = asyncio.run(H.highlight("quantum chromodynamics lagrangian", text))
    assert out["snippet"] == text  # nothing on-topic → full paragraph (never empty/misleading)


# --- answer-bearing sentence selection (Google-style featured snippet, zero-LLM) --------------

def test_query_answer_type_classifier():
    assert H._query_answer_type("how many searches per day") == "num"
    assert H._query_answer_type("average enterprise search volume") == "num"
    assert H._query_answer_type("when did the euro launch") == "when"
    assert H._query_answer_type("what is retrieval augmented generation") == "def"
    assert H._query_answer_type("who founded openai") == "who"
    assert H._query_answer_type("best project management tools") == "generic"


def test_answer_bonus_and_echo_penalty():
    # numeric question: number+unit sentence gets a gentle tie-breaker bump (never a big override,
    # and no negative penalty — a number-less sentence can still be the right answer)
    assert 0 < H._answer_bonus("num", "about 3.5 billion searches per day") <= 0.05
    assert H._answer_bonus("num", "search habits vary by region") == 0.0
    # question/echo demotion is the strong, safe signal (a question is never the featured answer)
    assert H._echo_penalty("How many searches per day?") >= 0.5
    assert H._echo_penalty("Many teams ask what RAG is") >= 0.3
    assert H._echo_penalty("The average person makes 4 searches a day.") == 0.0
    # the answer bonus must never be able to override the echo demotion
    assert H._answer_bonus("num", "x 5 billion searches") < H._echo_penalty("is it 5 billion?")


def test_best_sentence_picks_answer_over_echo():
    # lexical path (no vectors): the answer-bearing sentence must beat the question-echo
    _, s = H._best_sentence(
        "how many searches does the average person make per day",
        "How many searches does the average person make per day? "
        "The average person conducts between 3 and 4 searches every single day on Google. "
        "Search habits vary by region and device.", None, None)
    assert "3 and 4" in s and not s.strip().endswith("?")

    _, s2 = H._best_sentence(
        "what is retrieval augmented generation",
        "Many teams ask what retrieval augmented generation is. "
        "Retrieval augmented generation is a technique that combines a language model with a search index. "
        "It is popular in 2026.", None, None)
    assert "technique that combines" in s2


def test_quality_gate_rejects_scraped_nav_chrome():
    # scraped SERP/nav chrome that used to leak into snippets
    assert not H._is_quality_sentence(
        "false Search Clear search Close search Google apps Main menu 7520649278672503740 true Search settings")
    assert not H._is_quality_sentence("Home About Contact Home About Contact Menu Menu Menu Login Login Signup")
    assert not H._is_quality_sentence("Skip to navigation Main menu Google apps Search settings Sign out")
    # a long tracking/element id alone is enough
    assert not H._is_quality_sentence("The reference code for this entry is 7520649278672503740 exactly.")


def test_quality_gate_keeps_legitimate_prose():
    assert H._is_quality_sentence("The average person conducts three to four searches every day on Google.")
    assert H._is_quality_sentence("Google apps like Gmail and Docs are widely used by teams worldwide.")
    assert H._is_quality_sentence("In 2015 the company processed over 3.5 billion searches per day worldwide.")
    assert H._is_quality_sentence("Norway vs. France (Foxborough) kicks off the tournament on June 14.")
