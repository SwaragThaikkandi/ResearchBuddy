"""
review_agents.py  --  Write one review theme with a small team of LLM steps.

    plan    group the theme's papers into paragraphs, each with one point
    write   draft one paragraph from only its own papers' abstracts
    check   test every sentence against the abstracts it cites: first in code
            (find_problem), then by asking the model (_judge)
    revise  delete the sentences that failed; if that would lose a paper,
            rewrite the sentence instead and check it again

The workflow follows PaperOrchestra (Song et al. 2026, arXiv:2604.05018,
https://github.com/google-research/paper-orchestra, Apache-2.0): outline first,
a closed list of citations, and revisions that are kept only when they pass
review. No code is copied from it, and nothing here leaves the machine. What
differs is what a laptop-sized model needs: it sees one paragraph's papers at a
time and repairs one sentence at a time, because Qwen 3.5 4B often broke good
sentences when asked to rewrite a whole paragraph.

What the checks promise: every sentence cites a real key, every number is in an
abstract cited beside it, and no sentence repeats an abstract word for word.
What they do not: the model's own verdict on meaning. On 28 hand-labelled claims
Qwen 3.5 4B caught all 14 false ones and wrongly rejected 2 of 14 true ones,
which is a small sample, so the text still needs a human read.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional, TYPE_CHECKING

from researchbuddy.config import LLM_TEMPERATURE_LOW
from researchbuddy.core.llm import fix_mojibake

if TYPE_CHECKING:
    from researchbuddy.core.graph_model import HierarchicalResearchGraph, PaperMeta

logger = logging.getLogger(__name__)

MAX_PAPERS = 20              # per theme; the rest are counted as not covered
PAPERS_PER_PARAGRAPH = 4
MAX_REVISIONS = 2            # per sentence
ABSTRACT_CHARS = 700
COPIED_RUN = 8               # this many words in a row from an abstract = copied

_SYSTEM = (
    "You write literature reviews. You use only the facts you are given and "
    "you cite sources by their bracketed keys."
)


@dataclass
class Source:
    """What the model may know about one paper."""
    key: str
    title: str
    year: Optional[int]
    abstract: str


@dataclass
class ThemeDraft:
    text: str
    cited: list[str]
    not_covered: list[str]
    log: list[dict] = field(default_factory=list)


# ── Reading a draft ───────────────────────────────────────────────────────────

_CITE = re.compile(r"\[([^\[\]]+)\]")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping each citation with its sentence."""
    # "... by 18%. [key] Next" -> "... by 18% [key]. Next"
    text = re.sub(r"([.!?])\s*((?:\[[^\[\]]+\]\s*)+)(?=\s|$)",
                  lambda m: f" {m.group(2).strip()}{m.group(1)} ", text)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", " ".join(text.split()))
    return [p.strip() for p in parts if p.strip()]


def cited_keys(text: str) -> list[str]:
    """Every key inside square brackets, in order, without repeats."""
    keys = [k.strip(" `@") for group in _CITE.findall(text)
            for k in re.split(r"[,;]", group)]
    return list(dict.fromkeys(k for k in keys if k))


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def _word_runs(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + COPIED_RUN])
            for i in range(len(words) - COPIED_RUN + 1)}


def find_problem(sentence: str, sources: list[Source]) -> Optional[str]:
    """What is wrong with a sentence, as far as code can tell.  None if fine."""
    by_key = {s.key: s for s in sources}
    keys = cited_keys(sentence)
    prose = _CITE.sub(" ", sentence)

    unknown = [k for k in keys if k not in by_key]
    if unknown:
        return f"it cites [{unknown[0]}], which is not one of the papers"
    if not keys:
        return "it has no citation"
    # A number has to come from a paper cited in the same sentence.
    known = set().union(*(_numbers(f"{by_key[k].title} {by_key[k].abstract} "
                                   f"{by_key[k].year or ''}") for k in keys))
    invented = sorted(_numbers(prose) - known)
    if invented:
        return f"the number {invented[0]} is not in the abstract of the paper it cites"
    if _word_runs(prose) & set().union(*(_word_runs(s.abstract) for s in sources)):
        return "it repeats an abstract word for word"
    if re.search(r"\b(the|this|its) (abstract|source)\b", prose, flags=re.I):
        return "it talks about the abstract instead of the finding"
    if not re.search(r"[.!?][\"')]*$", sentence):
        return "it is cut off before the end"
    return None


def _clean(text: Optional[str]) -> str:
    """Remove markdown and headings the model adds despite instructions."""
    text = re.sub(r"[*_`]{1,3}(?=\S)|(?<=\S)[*_`]{1,3}", "", text or "")
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    return " ".join(" ".join(lines).split())


# ── Steps ─────────────────────────────────────────────────────────────────────

def _pick_papers(papers: list["PaperMeta"]) -> list["PaperMeta"]:
    """
    The papers to write about: best rated first, then newest.

    Papers without an abstract are left out. Given only a title, the model
    makes up the findings, and there is nothing to check them against.
    """
    ranked = sorted((p for p in papers if (p.abstract or "").strip()),
                    key=lambda p: (-(p.user_rating or 0), -(p.year or 0)))
    return sorted(ranked[:MAX_PAPERS], key=lambda p: (p.year or 0, p.title))


def _source(paper: "PaperMeta", key: str) -> Source:
    abstract = " ".join(fix_mojibake(paper.abstract or "").split())
    if len(abstract) > ABSTRACT_CHARS:
        abstract = abstract[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " ..."
    return Source(key, fix_mojibake(paper.title or "Untitled"), paper.year, abstract)


def _describe(sources: list[Source], abstract_chars: int = ABSTRACT_CHARS) -> str:
    return "\n".join(
        f"[{s.key}] {s.title} ({s.year or 'no date'})\n"
        f"  {s.abstract[:abstract_chars]}"
        for s in sources)


def _relations(papers: list["PaperMeta"], keys: dict[str, str],
               graph: Optional["HierarchicalResearchGraph"]) -> str:
    """Known citation relationships between these papers, as plain facts."""
    if graph is None:
        return ""
    lines = []
    for a in papers:
        for b in papers:
            if a is not b and graph.G_citation.has_edge(a.paper_id, b.paper_id):
                kind = graph.G_citation[a.paper_id][b.paper_id].get("cit_type")
                if kind and kind != "mentions":
                    lines.append(f"- [{keys[a.paper_id]}] {kind} [{keys[b.paper_id]}]")
    return ("\nKnown relationships (do not contradict them):\n"
            + "\n".join(lines) + "\n") if lines else ""


def _plan(client: Any, label: str, sources: list[Source]) -> list[tuple[str, list[str]]]:
    """Group papers into paragraphs.  Every paper lands in exactly one."""
    all_keys = [s.key for s in sources]
    if len(sources) <= PAPERS_PER_PARAGRAPH:
        return [(label, all_keys)]

    n = math.ceil(len(sources) / PAPERS_PER_PARAGRAPH)
    schema = {
        "type": "object",
        "properties": {"paragraphs": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "point": {"type": "string"},
                "papers": {"type": "array",
                           "items": {"type": "string", "enum": all_keys}},
            },
            "required": ["point", "papers"],
        }}},
        "required": ["paragraphs"],
    }
    answer = client.generate_json(
        f"Plan a literature review section on '{label}'.\n\n"
        f"Papers:\n{_describe(sources, 200)}\n\n"
        f"Group them into {n} paragraphs of 3 to 5 papers. Papers belong "
        "together when they study the same question or disagree with each "
        "other. For each paragraph give 'point', the one sentence it should "
        "argue, and 'papers', the keys it uses. Use every key once. Output JSON.",
        system=_SYSTEM, temperature=0.0, max_tokens=700, schema=schema)

    plan: list[tuple[str, list[str]]] = []
    left = list(all_keys)
    for item in (answer.get("paragraphs") or []) if isinstance(answer, dict) else []:
        if not isinstance(item, dict):
            continue
        mine = [k for k in dict.fromkeys(item.get("papers") or []) if k in left]
        left = [k for k in left if k not in mine]
        if mine:
            plan.append((str(item.get("point") or label), mine))
    size = PAPERS_PER_PARAGRAPH + 1
    plan = [(point, ks[i:i + size]) for point, ks in plan
            for i in range(0, len(ks), size)]
    # Papers the plan forgot join the shortest paragraph that has room.
    for k in left:
        shortest = min((ks for _, ks in plan), key=len, default=None)
        if shortest is None or len(shortest) >= size:
            plan.append((label, [k]))
        else:
            shortest.append(k)
    return plan


def _judge(client: Any, sentence: str, sources: list[Source]) -> Optional[str]:
    """Ask the model whether the cited abstracts support a sentence."""
    keys = cited_keys(sentence)
    # Writing down the evidence first makes the verdict more accurate.
    schema = {
        "type": "object",
        "properties": {
            "source_says": {"type": "string"},
            "verdict": {"type": "string", "enum": ["supported", "not supported"]},
        },
        "required": ["source_says", "verdict"],
    }
    answer = client.generate_json(
        f"Source: {_describe([s for s in sources if s.key in keys])}\n\n"
        f"Claim: {sentence}\n\n"
        "Is the claim supported by the source? First write 'source_says': what "
        "the source reports on this exact point, in a few words. Output JSON.",
        system="You check whether a claim is faithful to a source. Be strict: a "
               "claim that reverses, swaps or adds a finding is not supported.",
        temperature=0.0, max_tokens=160, schema=schema)
    if not isinstance(answer, dict):
        return "it could not be checked"
    if answer.get("verdict") == "supported":
        return None
    return ("the abstract does not support it; the abstract says: "
            f"{answer.get('source_says') or '(nothing on this point)'}")


def _review(client: Any, sentence: str, sources: list[Source]) -> Optional[str]:
    return find_problem(sentence, sources) or _judge(client, sentence, sources)


def _repair(client: Any, sentence: str, problem: Optional[str],
            sources: list[Source], log: list[dict]) -> Optional[str]:
    """
    Rewrite a sentence until it passes review.  None if it never does.

    ``sentence`` may be empty: then a new one is written about ``sources``.
    """
    entry: dict = {"sentence": sentence, "problem": problem, "revisions": []}
    log.append(entry)
    keys = [k for k in cited_keys(sentence) if k in {s.key for s in sources}]
    used = [s for s in sources if s.key in keys] or sources
    cite = " ".join(f"[{s.key}]" for s in used)
    for attempt in range(MAX_REVISIONS):
        task = (f"Rewrite this sentence from a literature review:\n{sentence}\n\n"
                f"Problem: {problem}\n" if sentence else
                "Write one sentence for a literature review that states the "
                "main finding of this source.\n"
                + (f"Avoid this problem: {problem}\n" if problem else ""))
        new = _clean(client.generate(
            f"Source:\n{_describe(used)}\n\n{task}\n"
            "Say only what the source says, in your own words, in one sentence. "
            f"End it with the citation {cite}. Output only the sentence.",
            system=_SYSTEM, max_tokens=130,
            temperature=LLM_TEMPERATURE_LOW + 0.3 * attempt))
        if not new:
            break
        parts = split_sentences(new)
        new_problem = ("it is more than one sentence" if len(parts) != 1
                       else _review(client, parts[0], sources))
        entry["revisions"].append({"sentence": new, "problem": new_problem})
        if new_problem is None:
            return parts[0]
        problem = new_problem
    return None


def _write_paragraph(client: Any, label: str, point: str,
                     sources: list[Source], relations: str) -> tuple[str, dict]:
    """Draft one paragraph, then review and repair it sentence by sentence."""
    log: dict = {"point": point, "papers": [s.key for s in sources], "repairs": []}
    draft = _clean(client.generate(
        f"Write one paragraph of a literature review on '{label}'.\n"
        f"The paragraph should argue: {point}\n\n"
        f"Papers:\n{_describe(sources)}\n{relations}\n"
        "Rules:\n"
        "- Every sentence ends with the key of the paper it is about, like "
        f"this: [{sources[0].key}]\n"
        "- Use every paper at least once\n"
        "- Compare the papers: say where they agree, differ or build on each "
        "other. Do not just summarise them one by one\n"
        "- Use only facts from the abstracts above, in your own words\n"
        "- Give a number only if it is in the abstract of the paper you cite\n"
        f"- {len(sources) + 1} to {len(sources) + 2} sentences of plain prose, "
        "with no heading and no list\n",
        system=_SYSTEM, temperature=LLM_TEMPERATURE_LOW,
        max_tokens=120 + 90 * len(sources)))
    if not draft:
        return "", log

    reviewed = [(s, _review(client, s, sources)) for s in split_sentences(draft)]
    covered = set(cited_keys(" ".join(s for s, problem in reviewed if not problem)))
    keys = {s.key for s in sources}
    kept: list[str] = []
    for sentence, problem in reviewed:
        if problem and (set(cited_keys(sentence)) & keys) <= covered:
            # Its papers are covered elsewhere; a rewrite would only repeat them.
            log["repairs"].append({"sentence": sentence, "problem": problem,
                                   "revisions": []})
            continue
        if problem:
            sentence = _repair(client, sentence, problem, sources, log["repairs"])
        if sentence:
            kept.append(sentence)
            covered.update(cited_keys(sentence))

    # A paper the draft skipped, or lost above, gets one sentence of its own.
    for s in sources:
        if s.key not in covered:
            sentence = _repair(client, "", None, [s], log["repairs"])
            if sentence:
                kept.append(sentence)
    return " ".join(kept), log


def write_theme(client: Any, theme: dict, keys: dict[str, str],
                graph: Optional["HierarchicalResearchGraph"] = None,
                ) -> Optional[ThemeDraft]:
    """
    Write the synthesis for one theme (a dict from ``review_builder.themes``).

    Returns None when the model produced nothing usable.
    """
    papers = _pick_papers(theme["papers"])
    if not papers:
        return None
    sources = {keys[p.paper_id]: _source(p, keys[p.paper_id]) for p in papers}
    paper_of = {keys[p.paper_id]: p for p in papers}

    paragraphs, log = [], []
    for point, ks in _plan(client, theme["label"], list(sources.values())):
        text, entry = _write_paragraph(
            client, theme["label"], point, [sources[k] for k in ks],
            _relations([paper_of[k] for k in ks], keys, graph))
        log.append(entry)
        if text:
            paragraphs.append(text)
    if not paragraphs:
        return None

    text = "\n\n".join(paragraphs)
    cited = [k for k in cited_keys(text) if k in sources]
    return ThemeDraft(
        text=text, cited=cited, log=log,
        not_covered=[keys[p.paper_id] for p in theme["papers"]
                     if keys[p.paper_id] not in cited])
