"""Tests for the plan / write / check / revise workflow (core/review_agents.py)."""

from __future__ import annotations

import pytest

from researchbuddy.core import review_agents as ra
from researchbuddy.core.graph_model import PaperMeta
from researchbuddy.core.review_agents import Source, find_problem, split_sentences

VARGA = Source("varga2014attention", "Attention increases drift rate", 2014,
               "Cueing attention to one stimulus raised drift rate by 18 percent "
               "without changing the decision bound in 24 observers.")
LIND = Source("lindqvist2017attention", "Attention lowers the bound", 2017,
              "In 40 observers attention reduced the bound and left drift rate "
              "unchanged.")
BOTH = [VARGA, LIND]

GOOD_1 = "One study found an 18 percent gain in drift rate [varga2014attention]."
GOOD_2 = "Another saw the bound fall instead [lindqvist2017attention]."
WRONG = "Attention sped up accumulation [lindqvist2017attention]."
LABEL = "Attention"


class ScriptedLLM:
    """
    Returns the given texts in order and records the prompts.

    The judge accepts everything except sentences listed in ``rejects``.
    """

    def __init__(self, *texts, plan=None, rejects=()):
        self.texts, self.plan, self.rejects = list(texts), plan, rejects
        self.prompts: list[str] = []
        self.judged: list[str] = []

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        return self.texts.pop(0) if self.texts else None

    def generate_json(self, prompt, schema=None, **kw):
        if "verdict" not in schema["properties"]:
            return self.plan
        self.judged.append(prompt)
        bad = any(r in prompt for r in self.rejects)
        return {"source_says": "drift rate unchanged",
                "verdict": "not supported" if bad else "supported"}


def _write(llm, sources=BOTH):
    return ra._write_paragraph(llm, LABEL, "point", sources, "")


def _papers(n):
    return [PaperMeta(paper_id=f"p{i}", title=f"Paper number {i}",
                      abstract=f"Finding {i} concerns topic {i}.",
                      authors=["A. Author"], year=2000 + i) for i in range(n)]


def _theme(papers):
    return {"label": "Attention", "papers": papers}


# ── Reading a draft ───────────────────────────────────────────────────────────

def test_split_keeps_a_trailing_citation_with_its_sentence():
    text = "Drift rose by 18%. [a2014x] Others disagree [b2017y]. The end."
    assert split_sentences(text) == [
        "Drift rose by 18% [a2014x].", "Others disagree [b2017y].", "The end."]


def test_split_does_not_break_decimals():
    assert len(split_sentences("The effect was 0.45 in one task. It held.")) == 2


def test_cited_keys_reads_grouped_citations():
    assert ra.cited_keys("x [a2014x; b2017y, `c2020z`] y [a2014x]") == [
        "a2014x", "b2017y", "c2020z"]


# ── Checks made in code ───────────────────────────────────────────────────────

@pytest.mark.parametrize("sentence", [
    GOOD_1, GOOD_2, "The 2017 result came later [lindqvist2017attention]."])
def test_good_sentences_pass(sentence):
    assert find_problem(sentence, BOTH) is None


@pytest.mark.parametrize("sentence, expected", [
    ("Later work agreed [smith2020fake].",                      "not one of the papers"),
    ("Attention matters in many ways.",                         "no citation"),
    ("Drift rate rose by 35 percent [varga2014attention].",     "number 35"),
    # 18 is real, but it belongs to the other paper.
    ("The bound fell by 18 percent [lindqvist2017attention].",  "number 18"),
    ("Cueing attention to one stimulus raised drift rate by 18 percent "
     "[varga2014attention].",                                   "word for word"),
    ("The abstract gives no details [varga2014attention].",     "talks about the abstract"),
    ("Taken together [varga2014attention] suggests that",       "cut off"),
])
def test_bad_sentences_are_found(sentence, expected):
    assert expected in find_problem(sentence, BOTH)


# ── Review and repair ─────────────────────────────────────────────────────────

def test_clean_draft_is_kept_unchanged():
    llm = ScriptedLLM(f"{GOOD_1} {GOOD_2}")
    text, log = _write(llm)
    assert text == f"{GOOD_1} {GOOD_2}"
    assert log["repairs"] == [] and len(llm.prompts) == 1


def test_misread_source_is_repaired_and_other_sentences_are_untouched():
    """The error Qwen made in testing: citing a paper for the opposite finding."""
    llm = ScriptedLLM(f"{GOOD_1} {WRONG}", GOOD_2, rejects=[WRONG])
    text, log = _write(llm)
    assert text == f"{GOOD_1} {GOOD_2}"
    assert "drift rate unchanged" in llm.prompts[1]        # told what is wrong
    assert VARGA.abstract not in llm.prompts[1]            # only the cited paper
    assert log["repairs"][0]["revisions"] == [{"sentence": GOOD_2, "problem": None}]


def test_judge_sees_only_the_cited_papers():
    llm = ScriptedLLM(f"{GOOD_1} {GOOD_2}")
    _write(llm)
    assert VARGA.abstract in llm.judged[0] and LIND.abstract not in llm.judged[0]


def test_sentence_that_cannot_be_repaired_is_deleted():
    tries = [WRONG] * (ra.MAX_REVISIONS + 1 + ra.MAX_REVISIONS)
    llm = ScriptedLLM(f"{GOOD_1} {WRONG}", *tries, rejects=[WRONG])
    text, _ = _write(llm)
    assert text == GOOD_1


def test_failed_sentence_is_just_deleted_when_its_papers_are_covered():
    llm = ScriptedLLM(f"{GOOD_1} {GOOD_2} {WRONG} So it all depends on the task.",
                      rejects=[WRONG])
    text, log = _write(llm)
    assert text == f"{GOOD_1} {GOOD_2}"
    assert len(llm.prompts) == 1                           # no rewriting
    assert [r["problem"][:2] for r in log["repairs"]] == ["th", "it"]


def test_paper_missing_from_the_draft_gets_its_own_sentence():
    llm = ScriptedLLM(GOOD_1, GOOD_2)
    text, _ = _write(llm)
    assert text == f"{GOOD_1} {GOOD_2}"


def test_unanswered_judge_does_not_count_as_approval():
    llm = ScriptedLLM(GOOD_1)
    llm.generate_json = lambda prompt, **kw: None
    assert ra._review(llm, GOOD_1, BOTH) == "it could not be checked"


# ── Planning ──────────────────────────────────────────────────────────────────

def test_plan_puts_every_paper_in_exactly_one_paragraph():
    sources = [Source(f"k{i}", f"T{i}", 2000 + i, "") for i in range(9)]
    llm = ScriptedLLM(plan={"paragraphs": [
        {"point": "A", "papers": ["k0", "k1", "k1", "nope"]},
        {"point": "B", "papers": ["k1", "k2", "k3", "k4", "k5", "k6", "k7"]},
    ]})
    plan = ra._plan(llm, "Theme", sources)
    placed = [k for _, ks in plan for k in ks]
    assert sorted(placed) == [f"k{i}" for i in range(9)]
    assert max(len(ks) for _, ks in plan) <= ra.PAPERS_PER_PARAGRAPH + 1
    assert min(len(ks) for _, ks in plan) >= 2        # no one-paper leftovers


@pytest.mark.parametrize("answer", [None, [], {"paragraphs": None},
                                    {"paragraphs": ["x"]}])
def test_unusable_plan_falls_back_to_date_order(answer):
    sources = [Source(f"k{i}", f"T{i}", 2000 + i, "") for i in range(6)]
    plan = ra._plan(ScriptedLLM(plan=answer), "Theme", sources)
    assert [k for _, ks in plan for k in ks] == [f"k{i}" for i in range(6)]


# ── Whole theme ───────────────────────────────────────────────────────────────

def test_write_theme_reports_papers_it_did_not_cover():
    papers = _papers(3)
    keys = {p.paper_id: f"key{i}" for i, p in enumerate(papers)}
    papers[2].abstract = ""                  # nothing to check claims against
    llm = ScriptedLLM("One thing holds [key0]. Another holds too [key1].")
    draft = ra.write_theme(llm, _theme(papers), keys)
    assert "key2" not in llm.prompts[0]
    assert draft.cited == ["key0", "key1"]
    assert draft.not_covered == ["key2"]


def test_large_theme_prefers_the_best_rated_papers():
    papers = _papers(30)
    papers[3].user_rating = 9.0
    picked = ra._pick_papers(papers)
    assert len(picked) == ra.MAX_PAPERS
    assert papers[3] in picked


def test_write_theme_returns_none_when_the_model_fails():
    papers = _papers(2)
    keys = {p.paper_id: p.paper_id for p in papers}
    assert ra.write_theme(ScriptedLLM(), _theme(papers), keys) is None


def test_contradictions_in_the_graph_reach_the_writer(graph_with_papers):
    g = graph_with_papers
    papers = g.all_papers()[:2]
    keys = {p.paper_id: f"key{i}" for i, p in enumerate(papers)}
    g.G_citation.add_edge(papers[1].paper_id, papers[0].paper_id,
                          cit_type="contradicts")
    llm = ScriptedLLM("A [key0]. B [key1].")
    ra.write_theme(llm, _theme(papers), keys, g)
    assert "[key1] contradicts [key0]" in llm.prompts[0]
