"""
llm.py  --  Local LLM interface ("The Voice").

Central module for all LLM interactions.  Every other module (arguer, searcher)
calls into this; none talk to Ollama directly.

Design philosophy:
  The causal graph is the BRAIN  --  it provides structure (influence flow,
  citation types, cluster assignments).  The LLM is the VOICE  --  it
  articulates graph facts in natural language.  The LLM operates INSIDE the
  cage of the graph:  it must never contradict what the graph says.

  Every prompt constructed by ``build_paper_context()`` includes explicit
  GRAPH RELATIONSHIPS that the LLM is instructed to follow verbatim.

Fallback:
  When Ollama is not running (or the configured model has not been pulled),
  ``is_available()`` returns False and all callers silently fall back to
  template-based generation.  ResearchBuddy is 100% functional without Ollama.
"""

from __future__ import annotations

import json
import logging
import re
import time
import requests
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from researchbuddy.core.graph_model import HierarchicalResearchGraph, PaperMeta

logger = logging.getLogger(__name__)

# Seconds to wait for one answer. The first request also loads the model from
# disk, which took 117 s on a laptop (Qwen 3.5 4B, RTX 3050).
REQUEST_TIMEOUT = 300


# â”€â”€ Status dataclass â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@dataclass
class LLMStatus:
    available: bool
    model_name: str
    gpu_name: Optional[str]   = None
    gpu_vram_mb: Optional[int] = None
    error: Optional[str]      = None


# â”€â”€ Mojibake repair â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_MOJIBAKE_MAP = {
    "\u00e2\u20ac\u2122": "\u2019",     # right single quote  (')
    "\u00e2\u20ac\u0153": "\u201c",     # left double quote   (\u201c)
    "\u00e2\u20ac\u009d": "\u201d",     # right double quote  (\u201d)
    "\u00e2\u20ac\u201c": "\u2014",     # em dash             (\u2014)
    "\u00e2\u20ac\u201d": "\u2013",     # en dash             (\u2013)
    "\u00e2\u20ac\u00a6": "\u2026",     # ellipsis            (\u2026)
    "\u00c2\u00a0": " ",               # non-breaking space artifact
}


def fix_mojibake(text: str) -> str:
    """Repair UTF-8-as-CP1252 mojibake (e.g. \u00e2\u20ac\u2122 -> ')."""
    if not text:
        return ""
    t = text
    # Try encoding round-trip: if text was UTF-8 decoded as CP1252
    try:
        fixed = t.encode("cp1252", errors="ignore").decode("utf-8", errors="ignore")
        if fixed and len(fixed) >= len(t) * 0.7:
            t = fixed
    except (UnicodeDecodeError, UnicodeEncodeError):
        pass
    # Apply known substitutions for partial fixes
    for bad, good in _MOJIBAKE_MAP.items():
        t = t.replace(bad, good)
    # Normalise smart quotes to ASCII (arguer templates use ASCII quotes)
    for old, new in [("\u2019", "'"), ("\u2018", "'"),
                     ("\u201c", '"'), ("\u201d", '"'),
                     ("\u2014", "--"), ("\u2013", "-"),
                     ("\u2026", "...")]:
        t = t.replace(old, new)
    # Strip remaining high-byte control chars
    t = re.sub(r"[\x80-\x9f]", "", t)
    return t


# â”€â”€ GPU detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def detect_gpu() -> dict:
    """Report GPU name and VRAM (or ``available=False`` with diagnostics)."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            # PyTorch versions expose either `total_memory` or `total_mem`.
            total_bytes = getattr(props, "total_memory", None)
            if total_bytes is None:
                total_bytes = getattr(props, "total_mem", None)
            vram = (int(total_bytes) // (1024 ** 2)) if total_bytes else None
            return {"available": True, "name": name, "vram_mb": vram}

        cuda_build = getattr(torch.version, "cuda", None)
        if not cuda_build:
            return {
                "available": False,
                "name": None,
                "vram_mb": None,
                "error": "PyTorch is CPU-only (no CUDA build)",
            }
        return {
            "available": False,
            "name": None,
            "vram_mb": None,
            "error": f"CUDA unavailable at runtime (torch CUDA build: {cuda_build})",
        }
    except ImportError:
        return {
            "available": False,
            "name": None,
            "vram_mb": None,
            "error": "PyTorch is not installed",
        }
    except Exception as e:
        return {
            "available": False,
            "name": None,
            "vram_mb": None,
            "error": f"CUDA probe failed ({e})",
        }

# â”€â”€ Paper context builder (THE CAGE) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def build_paper_context(
    papers: list["PaperMeta"],
    graph: "HierarchicalResearchGraph",
    max_papers: int = 5,
) -> str:
    """
    Build a structured text block encoding graph relationships as explicit facts.

    The LLM system prompt instructs it to follow these facts verbatim.
    This is the "cage" that constrains LLM output to match graph structure.
    """
    import networkx as nx

    papers = papers[:max_papers]
    if not papers:
        return "(no papers available)"

    lines: list[str] = []
    pid_to_idx: dict[str, int] = {}

    # â”€â”€ Paper descriptions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    for i, p in enumerate(papers, 1):
        pid_to_idx[p.paper_id] = i
        title = fix_mojibake(p.title or "Untitled")
        # Author string
        if p.authors:
            auth = p.authors[0].split(",")[0].split()[-1] if p.authors else "Unknown"
            if len(p.authors) > 1:
                auth += " et al."
        else:
            auth = "Unknown"
        year_str = f" ({p.year})" if p.year else ""

        lines.append(f"Paper {i}: \"{title}\" by {auth}{year_str}")

        # Cleaned abstract snippet
        abstract = fix_mojibake(p.abstract or "")
        if abstract:
            # Strip known metadata noise (light version)
            abstract = re.sub(r"https?://\S+", "", abstract)
            abstract = re.sub(r"doi\s*:\s*\S+", "", abstract, flags=re.I)
            abstract = re.sub(r"\s{2,}", " ", abstract).strip()
            snippet = abstract[:300]
            if len(abstract) > 300:
                snippet = snippet.rsplit(" ", 1)[0] + "..."
            lines.append(f"  Abstract: {snippet}")
        lines.append("")

    # â”€â”€ Graph relationships â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    relations: list[str] = []

    for i, pa in enumerate(papers):
        for j, pb in enumerate(papers):
            if i >= j:
                continue
            idx_a = pid_to_idx[pa.paper_id]
            idx_b = pid_to_idx[pb.paper_id]

            # Causal influence (from G_causal)
            if graph.G_causal.has_edge(pa.paper_id, pb.paper_id):
                conf = graph.G_causal[pa.paper_id][pb.paper_id].get(
                    "causal_confidence", 0.0
                )
                relations.append(
                    f"- Paper {idx_a} -> Paper {idx_b}: INFLUENCED "
                    f"(causal confidence: {conf:.2f})"
                )
            elif graph.G_causal.has_edge(pb.paper_id, pa.paper_id):
                conf = graph.G_causal[pb.paper_id][pa.paper_id].get(
                    "causal_confidence", 0.0
                )
                relations.append(
                    f"- Paper {idx_b} -> Paper {idx_a}: INFLUENCED "
                    f"(causal confidence: {conf:.2f})"
                )

            # Citation type (from G_citation)
            for u, v in [(pa.paper_id, pb.paper_id), (pb.paper_id, pa.paper_id)]:
                if graph.G_citation.has_edge(u, v):
                    cit_type = graph.G_citation[u][v].get("cit_type", "mentions")
                    u_idx = pid_to_idx[u]
                    v_idx = pid_to_idx[v]
                    relations.append(
                        f"- Paper {u_idx} {cit_type.upper()} Paper {v_idx} "
                        f"(citation relationship)"
                    )
                    break  # avoid duplicate

    # Cluster / niche assignments
    p2n = graph.paper_to_niche()
    niche_groups: dict[str, list[int]] = {}
    for p in papers:
        niche = p2n.get(p.paper_id)
        if niche:
            niche_groups.setdefault(niche, []).append(pid_to_idx[p.paper_id])
    for niche, indices in niche_groups.items():
        if len(indices) >= 2:
            idx_str = ", ".join(f"Paper {i}" for i in indices)
            relations.append(f"- {idx_str} are in the same niche: \"{niche}\"")

    if relations:
        lines.append("GRAPH RELATIONSHIPS (these are established facts "
                      "-- do not contradict):")
        lines.extend(relations)
        lines.append("")

    # â”€â”€ Causal chain (topological sort) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    paper_ids = {p.paper_id for p in papers}
    sub = graph.G_causal.subgraph(
        [n for n in graph.G_causal.nodes if n in paper_ids]
    ).copy()
    if sub.number_of_edges() > 0 and nx.is_directed_acyclic_graph(sub):
        chain = []
        for pid in nx.topological_sort(sub):
            if pid in pid_to_idx:
                p = next((pp for pp in papers if pp.paper_id == pid), None)
                if p:
                    year = f" ({p.year})" if p.year else ""
                    chain.append(f"Paper {pid_to_idx[pid]}{year}")
        if len(chain) >= 2:
            lines.append("CAUSAL CHAIN (intellectual influence flow):")
            lines.append("  " + " -> ".join(chain))
            lines.append("")

    return "\n".join(lines)


# -- Model output clean-up ----------------------------------------------------

def strip_thinking(text: str) -> str:
    """
    Drop a reasoning model's ``<think>`` block and return only the answer.

    An unclosed block means the token budget ran out mid-thought, so there is
    no answer and the result is empty.
    """
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.split("<think>", 1)[0].strip()


def parse_json(text: str) -> Any:
    """Parse JSON, tolerating prose or code fences around it.  None if absent."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            return decoder.raw_decode(text, m.start())[0]
        except json.JSONDecodeError:
            continue
    return None


# â”€â”€ Ollama client â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class OllamaClient:
    """
    Lightweight HTTP client for Ollama's REST API.

    Uses ``requests`` (already a project dependency) -- no extra packages.
    """

    def __init__(self, base_url: str, model: str):
        self._base = base_url.rstrip("/")
        self._model = model
        self._tag = model              # exact installed tag, set by the health check
        self._can_think = False        # model has a thinking mode (Qwen 3+)
        self._status: Optional[LLMStatus] = None

    # -- Health check ---------------------------------------------------------

    def _resolve_tag(self, installed: list[str]) -> Optional[str]:
        """
        Map the configured name onto an installed tag.

        A bare family name ("qwen3.5") may match any installed size, but an
        explicit size must match exactly: Ollama answers 404 for a tag it does
        not have, however similar the name.
        """
        by_name = {m.lower(): m for m in installed}
        want = self._model.lower()
        for name in (want, f"{want}:latest"):
            if name in by_name:
                return by_name[name]
        if ":" not in want:
            return next((m for low, m in by_name.items()
                         if low.split(":")[0] == want), None)
        return None

    def _unavailable(self, error: str) -> LLMStatus:
        return LLMStatus(available=False, model_name=self._model, error=error)

    def _check_health(self) -> LLMStatus:
        try:
            r = requests.get(f"{self._base}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m.get("name", "") for m in r.json().get("models", [])]
            tag = self._resolve_tag(models)
            if tag is None:
                avail = ", ".join(models[:5]) if models else "(none)"
                return self._unavailable(
                    f"Model '{self._model}' not found. "
                    f"Run: ollama pull {self._model}\n"
                    f"  Available models: {avail}"
                )

            # /api/tags only reads the catalogue, which still lists a model
            # whose weights were deleted. /api/show has to open the weights.
            r = requests.post(f"{self._base}/api/show",
                              json={"model": tag}, timeout=10)
            if r.status_code >= 400:
                return self._unavailable(
                    f"Model '{tag}' is listed but its files are missing or "
                    f"damaged. Run: ollama pull {tag}"
                )
            info = r.json()
            # Ollama "cloud" models look local but send every prompt to
            # Ollama's servers. ResearchBuddy keeps your work on this machine.
            if tag.lower().endswith("cloud") or info.get("remote_host"):
                return self._unavailable(
                    f"Model '{tag}' runs on Ollama's servers, not on this "
                    "computer. Choose a local model, e.g. qwen3.5:4b"
                )
            self._tag = tag
            self._can_think = "thinking" in (info.get("capabilities") or [])
        except requests.ConnectionError:
            return self._unavailable(
                "Ollama not running. Start with: ollama serve")
        except Exception as e:
            return self._unavailable(f"Ollama check failed: {e}")

        gpu = detect_gpu()
        return LLMStatus(
            available=True,
            model_name=tag,
            gpu_name=gpu.get("name"),
            gpu_vram_mb=gpu.get("vram_mb"),
        )

    def status(self, recheck: bool = False) -> LLMStatus:
        """Cached status. ``recheck`` probes again if the last check failed."""
        if self._status is None or (recheck and not self._status.available):
            self._status = self._check_health()
        return self._status

    def is_available(self) -> bool:
        return self.status().available

    # -- Text generation ------------------------------------------------------

    def _request(self, prompt: str, system: str, temperature: float,
                 max_tokens: int, stop: Optional[list[str]] = None,
                 fmt: Union[str, dict, None] = None) -> Optional[str]:
        """POST /api/generate.  Returns the answer text, or None on failure."""
        if not self.is_available():
            return None

        payload: dict = {
            "model": self._tag,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system
        if stop:
            payload["options"]["stop"] = stop
        if fmt:
            payload["format"] = fmt
        if self._can_think:
            # Thinking tokens count against num_predict, so with our short
            # budgets the model would run out before it starts answering.
            payload["think"] = False

        for attempt in range(3):
            try:
                r = requests.post(f"{self._base}/api/generate",
                                  json=payload, timeout=REQUEST_TIMEOUT)
                if 400 <= r.status_code < 500:
                    # Our request is wrong; repeating it cannot help.
                    logger.warning("[LLM] %s rejected the request (HTTP %s): %s",
                                   self._tag, r.status_code, r.text[:200])
                    return None
                r.raise_for_status()
                text = strip_thinking(r.json().get("response") or "")
                if text:
                    return text
                logger.debug("[LLM] %s returned an empty answer", self._tag)
            except requests.Timeout:
                logger.warning("[LLM] %s gave no answer within %d s -- a "
                               "smaller model may suit this machine better",
                               self._tag, REQUEST_TIMEOUT)
                return None
            except Exception as e:
                logger.debug("[LLM] attempt %d failed: %s", attempt + 1, e)
            if attempt < 2:
                time.sleep(1)
        logger.warning("[LLM] %s gave no usable answer after 3 attempts",
                       self._tag)
        return None

    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.7,
        max_tokens: int = 512,
        stop: Optional[list[str]] = None,
    ) -> Optional[str]:
        """
        Generate text via Ollama.  Returns None on any failure.

        Retries up to 2 times on transient errors, but not after a timeout.
        """
        return self._request(prompt, system, temperature, max_tokens, stop=stop)

    # -- JSON generation ------------------------------------------------------

    def generate_json(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.3,
        max_tokens: int = 512,
        schema: Optional[dict] = None,
    ) -> Any:
        """
        Generate and parse JSON.  Returns None on failure.

        ``schema`` (a JSON Schema) makes Ollama constrain decoding to that
        shape; without it any JSON value may come back.
        """
        text = self._request(prompt, system, temperature, max_tokens,
                             fmt=schema or "json")
        return parse_json(text) if text else None

    def generate_list(
        self,
        prompt: str,
        key: str,
        item_type: str,
        system: str = "",
        temperature: float = 0.3,
        max_tokens: int = 256,
    ) -> Optional[list]:
        """
        Generate a JSON list, sent by the model as ``{key: [...]}``.

        The object wrapper matters: in JSON mode models return an object even
        when asked for a bare array. A bare array is accepted too.
        """
        schema = {
            "type": "object",
            "properties": {key: {"type": "array",
                                 "items": {"type": item_type}}},
            "required": [key],
        }
        result = self.generate_json(prompt, system=system,
                                    temperature=temperature,
                                    max_tokens=max_tokens, schema=schema)
        if isinstance(result, dict):
            result = result.get(key)
        return result if isinstance(result, list) else None


# -- Singleton accessor -------------------------------------------------------

_client: Optional[OllamaClient] = None


def get_llm(model: Optional[str] = None) -> OllamaClient:
    """Get (or create) the singleton OllamaClient."""
    global _client
    if _client is None:
        from researchbuddy.config import LLM_MODEL, LLM_OLLAMA_URL
        _client = OllamaClient(
            base_url=LLM_OLLAMA_URL,
            model=model or LLM_MODEL,
        )
    return _client
