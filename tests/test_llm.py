"""
Tests for the Ollama client and the search/argument code that depends on it.

A fake Ollama stands in for the server, so no model or network is needed.
"""

from __future__ import annotations

import json

import pytest
import requests

import researchbuddy.core.llm as llm
from researchbuddy.core.llm import OllamaClient, parse_json, strip_thinking


class _Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status
        self.text = json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeOllama:
    """Answers /api/tags, /api/show and /api/generate like the real server."""

    def __init__(self, installed, broken=(), capabilities=("completion",),
                 answers=()):
        self.installed = list(installed)
        self.broken = set(broken)             # listed, but weights are gone
        self.capabilities = list(capabilities)
        self.answers = list(answers)          # str, _Resp or Exception
        self.remote_host = None               # set for an Ollama cloud model
        self.sent: list[dict] = []            # /api/generate payloads

    def get(self, url, timeout=None):
        assert url.endswith("/api/tags")
        return _Resp({"models": [{"name": m} for m in self.installed]})

    def post(self, url, json=None, timeout=None):
        model = json["model"]
        missing = model not in self.installed or model in self.broken
        if url.endswith("/api/show"):
            if missing:
                return _Resp({"error": "read GGUF metadata"}, 500)
            return _Resp({"capabilities": self.capabilities,
                          "remote_host": self.remote_host})
        self.sent.append(json)
        if missing:
            return _Resp({"error": f"model '{model}' not found"}, 404)
        answer = self.answers.pop(0) if self.answers else ""
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, _Resp) else _Resp({"response": answer})


@pytest.fixture()
def ollama(monkeypatch):
    """Install a FakeOllama; returns a factory giving (client, server)."""
    monkeypatch.setattr(llm, "detect_gpu", lambda: {"available": False})
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)

    def make(model="qwen3.5:4b", **kw):
        server = FakeOllama(**{"installed": [model], **kw})
        monkeypatch.setattr(llm.requests, "get", server.get)
        monkeypatch.setattr(llm.requests, "post", server.post)
        client = OllamaClient("http://localhost:11434", model)
        monkeypatch.setattr(llm, "_client", client)
        return client, server

    return make


# ── Finding the model ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("want, installed, expected", [
    ("qwen3.5:4b", ["phi3.5:latest", "qwen3.5:4b"], "qwen3.5:4b"),
    ("phi3.5",     ["phi3.5:latest"],               "phi3.5:latest"),
    ("Qwen3.5:4B", ["qwen3.5:4b"],                  "qwen3.5:4b"),
    ("qwen3.5",    ["qwen3.5:9b"],                  "qwen3.5:9b"),
    # A different size, or a longer family name, is a different model.
    ("qwen3.5:4b", ["qwen3.5:9b"],                  None),
    ("qwen3.5:4b", ["qwen3.5:4b-q8_0"],             None),
    ("qwen3",      ["qwen3-coder:30b"],             None),
])
def test_tag_resolution(ollama, want, installed, expected):
    client, _ = ollama(want, installed=installed)
    assert client.is_available() is (expected is not None)
    if expected:
        assert client.status().model_name == expected
    else:
        assert f"ollama pull {want}" in client.status().error


def test_generate_uses_the_resolved_tag(ollama):
    client, server = ollama("qwen3.5", installed=["qwen3.5:9b"], answers=["hi"])
    assert client.generate("x") == "hi"
    assert server.sent[0]["model"] == "qwen3.5:9b"


def test_listed_model_with_missing_weights_is_unavailable(ollama):
    client, server = ollama(broken=["qwen3.5:4b"])
    st = client.status()
    assert not st.available
    assert "missing or damaged" in st.error
    assert "ollama pull qwen3.5:4b" in st.error
    assert client.generate("x") is None
    assert server.sent == []


@pytest.mark.parametrize("tag, remote_host", [
    ("qwen3.5:cloud", None),
    ("qwen3.5:397b-cloud", None),
    ("my-alias:latest", "https://ollama.com:443"),
])
def test_cloud_models_are_refused(ollama, tag, remote_host):
    """Local-only: a cloud model would send the user's work off the machine."""
    client, server = ollama(tag)
    server.remote_host = remote_host
    assert not client.is_available()
    assert "Ollama's servers" in client.status().error
    assert client.generate("my unpublished idea") is None
    assert server.sent == []


def test_recheck_notices_a_newly_pulled_model(ollama):
    client, server = ollama(installed=[])
    assert not client.is_available()
    server.installed.append("qwen3.5:4b")
    assert not client.status().available              # cached
    assert client.status(recheck=True).available
    assert client.is_available()


# ── Thinking models ───────────────────────────────────────────────────────────

def test_thinking_is_switched_off_only_where_it_exists(ollama):
    client, server = ollama(capabilities=["completion", "thinking"], answers=["a"])
    client.generate("x")
    assert server.sent[0]["think"] is False

    client, server = ollama("phi3.5", installed=["phi3.5:latest"], answers=["a"])
    client.generate("x")
    assert "think" not in server.sent[0]


@pytest.mark.parametrize("raw, answer", [
    ("plain", "plain"),
    ("<think>hmm</think>\n\nanswer", "answer"),
    ("hmm, so</think>answer", "answer"),
    ("<think>ran out of tok", ""),
])
def test_strip_thinking(raw, answer):
    assert strip_thinking(raw) == answer


# ── Failure handling ──────────────────────────────────────────────────────────

def test_rejected_request_is_not_retried(ollama):
    client, server = ollama(answers=[_Resp({"error": "bad"}, 400), "late"])
    assert client.generate("x") is None
    assert len(server.sent) == 1


def test_timeout_is_not_retried(ollama):
    client, server = ollama(answers=[requests.Timeout(), "late"])
    assert client.generate("x") is None
    assert len(server.sent) == 1


def test_transient_errors_are_retried(ollama):
    client, server = ollama(
        answers=[_Resp({}, 500), requests.ConnectionError(), "ok"])
    assert client.generate("x") == "ok"
    assert len(server.sent) == 3


# ── JSON ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, value", [
    ('{"a": [1]}', {"a": [1]}),
    ('```json\n[1, 2]\n```', [1, 2]),
    ('Sure [see below]: {"a": 1} done', {"a": 1}),
    ("no json here", None),
])
def test_parse_json(raw, value):
    assert parse_json(raw) == value


@pytest.mark.parametrize("raw, value", [
    ('{"queries": ["a", "b"]}', ["a", "b"]),
    ('["a", "b"]', ["a", "b"]),
    ('{"other": 1}', None),
    ("garbage", None),
])
def test_generate_list(ollama, raw, value):
    client, server = ollama(answers=[raw])
    assert client.generate_list("x", key="queries", item_type="string") == value
    fmt = server.sent[0]["format"]
    assert fmt["required"] == ["queries"]
    assert fmt["properties"]["queries"]["items"] == {"type": "string"}


# ── Search features end to end ────────────────────────────────────────────────

@pytest.fixture()
def cache_dir(monkeypatch, tmp_path):
    import researchbuddy.config as cfg
    monkeypatch.setattr(cfg, "SEARCH_CACHE_DIR", tmp_path)
    return tmp_path


def test_query_expansion_uses_the_model_answer(ollama, cache_dir):
    from researchbuddy.core.searcher import _expand_query
    queries = ["attention gain in cortex", "evidence accumulation models",
               "perceptual choice and attention"]
    ollama(answers=[json.dumps({"queries": queries})])
    assert _expand_query("How does attention shape choice?", ["cortex"]) == queries


def test_rerank_applies_the_model_order(ollama, cache_dir, sample_papers):
    from researchbuddy.core.searcher import _llm_rerank
    ollama(answers=['{"ranking": [4, 2, 0, 1, 3]}'])
    out = _llm_rerank("reinforcement learning", sample_papers)
    assert [p.paper_id for p in out] == [
        "test_004", "test_002", "test_000", "test_001", "test_003"]


def test_rerank_keeps_order_when_the_answer_is_unusable(ollama, cache_dir,
                                                        sample_papers):
    from researchbuddy.core.searcher import _llm_rerank
    ollama(answers=['{"ranking": [99, 98]}'])
    assert _llm_rerank("q", sample_papers) == sample_papers


# ── Argument quality gate ─────────────────────────────────────────────────────

def test_quality_gate_accepts_there_is(sample_papers):
    from researchbuddy.core.arguer import _validate_llm_output
    body = ("There is broad agreement that uncertainty shapes choice (2015). "
            "Later work extended this account to primate attention (2016).")
    assert _validate_llm_output(body, sample_papers)
    assert not _validate_llm_output("Here is a paragraph. " + body, sample_papers)
    assert not _validate_llm_output(body + " As an AI, I cannot say.", sample_papers)
