"""
Complete Test Suite — Context Collapse Detection Backend
=========================================================
Covers:
  Layer 1 — Unit: NLP functions, store logic, rate limiter, rephraser
  Layer 2 — Integration: full HTTP request/response via TestClient
  Layer 3 — Edge cases: auth, rate limit, export, WebSocket, error paths

All tests mock EmbedderSingleton so no model download is required.
SQLite is disabled via DISABLE_SQLITE=True for all tests.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

# ---- Force SQLite off and auth off for tests --------------------------------
os.environ["DISABLE_SQLITE"] = "True"
os.environ["API_KEY"] = ""
os.environ["RATE_LIMIT_RPM"] = "0"  # disable rate limit for most tests

FAKE_DIM = 384
_call_counter = {"n": 0}
_counter_lock = threading.Lock()


def make_unit_vector(seed: int = 0, dim: int = FAKE_DIM) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture(scope="session")
def mock_embedder():
    def fake_embed(text: str) -> np.ndarray:
        with _counter_lock:
            _call_counter["n"] += 1
            n = _call_counter["n"]
        return make_unit_vector(seed=n)

    mock = MagicMock()
    mock.embed.side_effect = fake_embed
    mock.is_loaded.return_value = True
    return mock


@pytest.fixture(scope="session")
def client(mock_embedder):
    with (
        patch("app.nlp.embedder.EmbedderSingleton.get", return_value=mock_embedder),
        patch("app.nlp.embedder.EmbedderSingleton.is_loaded", return_value=True),
        patch("app.nlp.embedder.EmbedderSingleton._instance", mock_embedder),
    ):
        from app.main import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


def _create_conv(client) -> str:
    return client.post("/api/v1/conversations").json()["conversation_id"]


def _analyse(client, cid: str, text: str, speaker: str = "A") -> dict:
    resp = client.post(
        f"/api/v1/conversations/{cid}/analyse",
        json={"text": text, "speaker": speaker},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


# ===========================================================================
# 1. Unit — cosine similarity
# ===========================================================================

class TestCosineSimilarity:
    def test_identical_vectors(self):
        from app.nlp.similarity import cosine_similarity
        v = make_unit_vector(0)
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors(self):
        from app.nlp.similarity import cosine_similarity
        a = np.zeros(4, dtype=np.float32); a[0] = 1.0
        b = np.zeros(4, dtype=np.float32); b[1] = 1.0
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)

    def test_anti_parallel_clipped_to_zero(self):
        from app.nlp.similarity import cosine_similarity
        a = make_unit_vector(1)
        assert 0.0 <= cosine_similarity(a, -a) <= 1.0

    def test_shape_mismatch_raises(self):
        from app.nlp.similarity import cosine_similarity
        with pytest.raises(ValueError, match="shape mismatch"):
            cosine_similarity(np.ones(4), np.ones(8))

    def test_result_in_zero_one(self):
        from app.nlp.similarity import cosine_similarity
        for i in range(20):
            a, b = make_unit_vector(i), make_unit_vector(i + 100)
            score = cosine_similarity(a, b)
            assert 0.0 <= score <= 1.0


class TestContextVector:
    def test_single_embedding_returns_itself(self):
        from app.nlp.similarity import compute_context_vector
        v = make_unit_vector(42)
        np.testing.assert_allclose(compute_context_vector([v]), v, atol=1e-5)

    def test_result_is_unit_norm(self):
        from app.nlp.similarity import compute_context_vector
        vecs = [make_unit_vector(i) for i in range(10)]
        assert np.linalg.norm(compute_context_vector(vecs)) == pytest.approx(1.0, abs=1e-5)

    def test_empty_raises(self):
        from app.nlp.similarity import compute_context_vector
        with pytest.raises(ValueError, match="empty"):
            compute_context_vector([])

    def test_inconsistent_shapes_raises(self):
        from app.nlp.similarity import compute_context_vector
        with pytest.raises(ValueError):
            compute_context_vector([make_unit_vector(0, 4), make_unit_vector(1, 8)])


# ===========================================================================
# 2. Unit — ambiguity detector
# ===========================================================================

class TestAmbiguityDetector:
    def test_clear_message_scores_zero(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("Please submit the quarterly report by Friday 5 PM.")
        assert r.ambiguity_score == 0.0
        assert r.found_vague_words == []

    def test_detects_soon(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("I'll send it soon.")
        assert "soon" in r.found_temporal_vague
        assert r.ambiguity_score > 0

    def test_detects_multiple_vague(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("Maybe someone will handle it somehow.")
        assert r.ambiguity_score > 0
        assert len(r.found_vague_words) > 0

    def test_score_capped_at_one(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("Maybe perhaps soon someone will do something somewhere somehow.")
        assert 0.0 <= r.ambiguity_score <= 1.0

    def test_empty_string(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("")
        assert r.ambiguity_score == 0.0

    def test_case_insensitive(self):
        from app.nlp.ambiguity import detect_ambiguity
        r1 = detect_ambiguity("SOON we will finish.")
        r2 = detect_ambiguity("soon we will finish.")
        assert r1.found_temporal_vague == r2.found_temporal_vague

    def test_no_partial_match_in_submit(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("Please submit the form.")
        for word in r.found_vague_words:
            assert word != "it", "'it' must not match inside 'submit'"

    def test_temporal_subset_of_vague(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("I'll do it later probably.")
        for t in r.found_temporal_vague:
            assert t in r.found_vague_words, f"Temporal '{t}' not in found_vague_words"

    def test_multi_word_phrase_detected(self):
        from app.nlp.ambiguity import detect_ambiguity
        r = detect_ambiguity("I'll finish it in a bit.")
        assert "in a bit" in r.found_temporal_vague or "in a bit" in r.found_vague_words


# ===========================================================================
# 3. Unit — rephraser
# ===========================================================================

class TestRephraser:
    def _amb(self, vague=None, temporal=None, score=0.5):
        from app.schemas.models import AmbiguityDetail
        return AmbiguityDetail(
            found_vague_words=vague or [],
            found_temporal_vague=temporal or [],
            ambiguity_score=score,
        )

    def test_no_ambiguity_returns_empty(self):
        from app.services.rephraser import generate_rephrase_suggestions
        r = generate_rephrase_suggestions("Submit the report by Friday.", self._amb())
        assert r == []

    def test_temporal_generates_suggestion(self):
        from app.services.rephraser import generate_rephrase_suggestions
        amb = self._amb(vague=["soon"], temporal=["soon"])
        r = generate_rephrase_suggestions("I'll send it soon.", amb)
        assert len(r) >= 1
        assert r[0].original_phrase == "soon"
        assert r[0].suggestion_type == "temporal"
        assert len(r[0].alternatives) > 0
        assert "soon" not in r[0].example_rewrite or r[0].example_rewrite != "I'll send it soon."

    def test_general_vague_generates_suggestion(self):
        from app.services.rephraser import generate_rephrase_suggestions
        amb = self._amb(vague=["maybe"], temporal=[])
        r = generate_rephrase_suggestions("Maybe we can proceed.", amb)
        assert len(r) >= 1
        assert r[0].suggestion_type == "general"

    def test_no_duplicates(self):
        from app.services.rephraser import generate_rephrase_suggestions
        amb = self._amb(vague=["soon", "soon"], temporal=["soon", "soon"])
        r = generate_rephrase_suggestions("I'll do it soon soon.", amb)
        phrases = [s.original_phrase for s in r]
        assert len(phrases) == len(set(phrases))

    def test_temporal_before_general(self):
        from app.services.rephraser import generate_rephrase_suggestions
        amb = self._amb(vague=["soon", "maybe"], temporal=["soon"])
        r = generate_rephrase_suggestions("Maybe I'll finish soon.", amb)
        types = [s.suggestion_type for s in r]
        # temporal should appear before general
        if "temporal" in types and "general" in types:
            assert types.index("temporal") < types.index("general")


# ===========================================================================
# 4. Unit — similarity calculation
# ===========================================================================

class TestCalculateSimilarity:
    def test_no_history_returns_sufficient_false(self):
        from app.nlp.similarity import calculate_similarity
        r = calculate_similarity(make_unit_vector(0), [])
        assert r.sufficient_context is False
        assert r.similarity_score == 1.0
        assert r.context_messages_used == 0

    def test_with_history_valid_score(self):
        from app.nlp.similarity import calculate_similarity
        history = [make_unit_vector(i) for i in range(3)]
        r = calculate_similarity(make_unit_vector(99), history)
        assert r.sufficient_context is True
        assert 0.0 <= r.similarity_score <= 1.0

    def test_context_window_capped(self):
        from app.nlp.similarity import calculate_similarity
        from app.core.config import settings
        history = [make_unit_vector(i) for i in range(settings.CONTEXT_WINDOW_SIZE + 5)]
        r = calculate_similarity(make_unit_vector(999), history)
        assert r.context_messages_used == settings.CONTEXT_WINDOW_SIZE


# ===========================================================================
# 5. Unit — risk formula
# ===========================================================================

class TestRiskFormula:
    def test_weights_sum_to_one(self):
        from app.nlp.detector import _W_SIM, _W_AMB
        assert abs(_W_SIM + _W_AMB - 1.0) < 1e-9

    def test_perfect_message_is_low_risk(self):
        from app.schemas.models import AmbiguityDetail, SimilarityDetail
        from app.nlp.detector import _compute_risk_score, _assign_risk_level, RiskLevel
        amb = AmbiguityDetail(found_vague_words=[], found_temporal_vague=[], ambiguity_score=0.0)
        sim = SimilarityDetail(similarity_score=1.0, context_messages_used=1, sufficient_context=True)
        score = _compute_risk_score(sim, amb)
        assert score == 0.0
        assert _assign_risk_level(score) == RiskLevel.LOW

    def test_vague_low_similarity_is_high_risk(self):
        from app.schemas.models import AmbiguityDetail, SimilarityDetail
        from app.nlp.detector import _compute_risk_score, _assign_risk_level, RiskLevel
        amb = AmbiguityDetail(found_vague_words=["soon", "it"], found_temporal_vague=["soon"], ambiguity_score=0.8)
        sim = SimilarityDetail(similarity_score=0.2, context_messages_used=1, sufficient_context=True)
        score = _compute_risk_score(sim, amb)
        assert score >= 0.60
        assert _assign_risk_level(score) == RiskLevel.HIGH

    def test_no_context_zeroes_sim_component(self):
        from app.schemas.models import AmbiguityDetail, SimilarityDetail
        from app.nlp.detector import _compute_risk_score
        amb = AmbiguityDetail(found_vague_words=[], found_temporal_vague=[], ambiguity_score=0.0)
        sim = SimilarityDetail(similarity_score=0.0, context_messages_used=0, sufficient_context=False)
        assert _compute_risk_score(sim, amb) == 0.0

    def test_score_always_in_zero_one(self):
        from app.schemas.models import AmbiguityDetail, SimilarityDetail
        from app.nlp.detector import _compute_risk_score
        for sim_s in [0.0, 0.3, 0.7, 1.0]:
            for amb_s in [0.0, 0.5, 1.0]:
                amb = AmbiguityDetail(found_vague_words=[], found_temporal_vague=[], ambiguity_score=amb_s)
                sim = SimilarityDetail(similarity_score=sim_s, context_messages_used=1, sufficient_context=True)
                score = _compute_risk_score(sim, amb)
                assert 0.0 <= score <= 1.0, f"Score {score} out of bounds for sim={sim_s} amb={amb_s}"


# ===========================================================================
# 6. Unit — ConversationStore
# ===========================================================================

class TestConversationStore:
    def setup_method(self):
        from app.storage.conversation_store import ConversationStore
        self.store = ConversationStore()

    def test_create_and_get(self):
        conv = self.store.create_conversation()
        got  = self.store.get_conversation(conv.conversation_id)
        assert got.conversation_id == conv.conversation_id

    def test_get_nonexistent_raises_404(self):
        from app.core.exceptions import ConversationNotFoundError
        with pytest.raises(ConversationNotFoundError):
            self.store.get_conversation("ghost")

    def test_delete_removes(self):
        from app.core.exceptions import ConversationNotFoundError
        conv = self.store.create_conversation()
        self.store.delete_conversation(conv.conversation_id)
        with pytest.raises(ConversationNotFoundError):
            self.store.get_conversation(conv.conversation_id)

    def test_delete_nonexistent_raises(self):
        from app.core.exceptions import ConversationNotFoundError
        with pytest.raises(ConversationNotFoundError):
            self.store.delete_conversation("ghost")

    def test_first_message_sees_empty_history(self):
        from app.schemas.models import Speaker
        conv = self.store.create_conversation()
        _, hist = self.store.add_message(conv.conversation_id, "Hello", Speaker.A, make_unit_vector(1))
        assert hist == []

    def test_second_message_sees_first(self):
        from app.schemas.models import Speaker
        conv = self.store.create_conversation()
        v1 = make_unit_vector(1)
        self.store.add_message(conv.conversation_id, "First", Speaker.A, v1)
        _, hist = self.store.add_message(conv.conversation_id, "Second", Speaker.B, make_unit_vector(2))
        assert len(hist) == 1
        np.testing.assert_array_equal(hist[0], v1)

    def test_message_limit_raises(self):
        from app.core.exceptions import MessageLimitError
        from app.core.config import settings
        from app.schemas.models import Speaker
        conv = self.store.create_conversation()
        v = make_unit_vector(0)
        for i in range(settings.MAX_CONVERSATION_MESSAGES):
            self.store.add_message(conv.conversation_id, f"m{i}", Speaker.A, v)
        with pytest.raises(MessageLimitError):
            self.store.add_message(conv.conversation_id, "overflow", Speaker.A, v)

    def test_list_conversations(self):
        for _ in range(3):
            self.store.create_conversation()
        result = self.store.list_conversations()
        assert result.total == 3

    def test_thread_safety_20_concurrent_adds(self):
        from app.schemas.models import Speaker
        conv = self.store.create_conversation()
        errors: list[Exception] = []

        def add_5():
            try:
                for i in range(5):
                    self.store.add_message(conv.conversation_id, f"t{i}", Speaker.A, make_unit_vector(i))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=add_5) for _ in range(4)]
        for t in threads: t.start()
        for t in threads: t.join()

        assert not errors
        assert conv.message_count == 20


# ===========================================================================
# 7. Unit — rate limiter
# ===========================================================================

class TestRateLimiter:
    def test_allows_within_limit(self):
        from app.middleware.rate_limit import _SlidingWindowLimiter
        lim = _SlidingWindowLimiter(max_requests=5, window_seconds=60)
        for _ in range(5):
            assert lim.is_allowed("client") is True

    def test_blocks_at_limit(self):
        from app.middleware.rate_limit import _SlidingWindowLimiter
        lim = _SlidingWindowLimiter(max_requests=3, window_seconds=60)
        for _ in range(3):
            lim.is_allowed("client")
        assert lim.is_allowed("client") is False

    def test_different_keys_independent(self):
        from app.middleware.rate_limit import _SlidingWindowLimiter
        lim = _SlidingWindowLimiter(max_requests=2, window_seconds=60)
        lim.is_allowed("a"); lim.is_allowed("a")
        assert lim.is_allowed("a") is False
        assert lim.is_allowed("b") is True  # b unaffected

    def test_reset_key_clears_state(self):
        from app.middleware.rate_limit import _SlidingWindowLimiter
        lim = _SlidingWindowLimiter(max_requests=2, window_seconds=60)
        lim.is_allowed("x"); lim.is_allowed("x")
        assert lim.is_allowed("x") is False
        lim.reset_key("x")
        assert lim.is_allowed("x") is True

    def test_remaining_decrements(self):
        from app.middleware.rate_limit import _SlidingWindowLimiter
        lim = _SlidingWindowLimiter(max_requests=5, window_seconds=60)
        assert lim.remaining("ip") == 5
        lim.is_allowed("ip")
        assert lim.remaining("ip") == 4

    def test_ws_limiter_allows_and_blocks(self):
        from app.middleware.rate_limit import WebSocketRateLimiter
        from app.core.config import settings
        old = settings.WS_RATE_LIMIT_RPM
        settings.WS_RATE_LIMIT_RPM = 3
        try:
            lim = WebSocketRateLimiter()
            for _ in range(3):
                assert lim.is_allowed() is True
            assert lim.is_allowed() is False
        finally:
            settings.WS_RATE_LIMIT_RPM = old


# ===========================================================================
# 8. Integration — Health
# ===========================================================================

class TestHealthEndpoint:
    def test_returns_200(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "ok"
        assert "model_loaded" in d
        assert "uptime_seconds" in d
        assert d["version"] == "1.0.0"


# ===========================================================================
# 9. Integration — Conversation CRUD
# ===========================================================================

class TestConversationEndpoints:
    def test_create_returns_201_with_uuid(self, client):
        r = client.post("/api/v1/conversations")
        assert r.status_code == 201
        d = r.json()
        assert "conversation_id" in d
        uuid.UUID(d["conversation_id"])  # valid UUID

    def test_list_returns_summary(self, client):
        client.post("/api/v1/conversations")
        r = client.get("/api/v1/conversations")
        assert r.status_code == 200
        d = r.json()
        assert "conversations" in d
        assert "total" in d
        assert d["total"] >= 1

    def test_get_detail(self, client):
        cid = _create_conv(client)
        r = client.get(f"/api/v1/conversations/{cid}")
        assert r.status_code == 200
        d = r.json()
        assert d["conversation_id"] == cid
        assert d["message_count"] == 0
        assert d["messages"] == []

    def test_get_nonexistent_returns_404(self, client):
        r = client.get("/api/v1/conversations/nonexistent")
        assert r.status_code == 404

    def test_delete_returns_204(self, client):
        cid = _create_conv(client)
        r = client.delete(f"/api/v1/conversations/{cid}")
        assert r.status_code == 204
        assert client.get(f"/api/v1/conversations/{cid}").status_code == 404

    def test_delete_nonexistent_returns_404(self, client):
        r = client.delete("/api/v1/conversations/ghost")
        assert r.status_code == 404


# ===========================================================================
# 10. Integration — Analysis
# ===========================================================================

class TestAnalysisEndpoints:
    def test_analyse_returns_full_schema(self, client):
        cid = _create_conv(client)
        d = _analyse(client, cid, "Submit report by Friday 5 PM.")
        assert d["conversation_id"] == cid
        assert "message_id" in d
        assert d["risk_level"] in ("low", "medium", "high")
        assert 0.0 <= d["risk_score"] <= 1.0
        assert "ambiguity" in d
        assert "similarity" in d
        assert "rephrase_suggestions" in d
        assert isinstance(d["suggestions"], list)

    def test_first_message_no_context(self, client):
        cid = _create_conv(client)
        d = _analyse(client, cid, "Hello.")
        assert d["similarity"]["sufficient_context"] is False
        assert d["similarity"]["context_messages_used"] == 0

    def test_second_message_has_context(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "First message.")
        d = _analyse(client, cid, "Second message.")
        assert d["similarity"]["sufficient_context"] is True
        assert d["similarity"]["context_messages_used"] >= 1

    def test_vague_message_flagged(self, client):
        cid = _create_conv(client)
        d = _analyse(client, cid, "I'll do it soon.")
        assert "soon" in d["ambiguity"]["found_temporal_vague"]

    def test_rephrase_suggestion_for_soon(self, client):
        cid = _create_conv(client)
        d = _analyse(client, cid, "I'll finish it soon.")
        rephrases = d["rephrase_suggestions"]
        assert len(rephrases) >= 1
        phrases = [r["original_phrase"] for r in rephrases]
        assert "soon" in phrases

    def test_message_stored_in_conversation(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "Stored message.")
        detail = client.get(f"/api/v1/conversations/{cid}").json()
        assert detail["message_count"] == 1
        assert detail["messages"][0]["text"] == "Stored message."

    def test_stored_message_has_risk_fields(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "Maybe do it soon.")
        detail = client.get(f"/api/v1/conversations/{cid}").json()
        msg = detail["messages"][0]
        assert "risk_level" in msg
        assert "risk_score" in msg

    def test_nonexistent_conversation_returns_404(self, client):
        r = client.post("/api/v1/conversations/ghost/analyse",
                        json={"text": "Hello.", "speaker": "A"})
        assert r.status_code == 404

    def test_empty_text_returns_422(self, client):
        cid = _create_conv(client)
        r = client.post(f"/api/v1/conversations/{cid}/analyse",
                        json={"text": "", "speaker": "A"})
        assert r.status_code == 422

    def test_whitespace_only_returns_422(self, client):
        cid = _create_conv(client)
        r = client.post(f"/api/v1/conversations/{cid}/analyse",
                        json={"text": "   ", "speaker": "A"})
        assert r.status_code == 422

    def test_text_too_long_returns_422(self, client):
        cid = _create_conv(client)
        r = client.post(f"/api/v1/conversations/{cid}/analyse",
                        json={"text": "x" * 2001, "speaker": "A"})
        assert r.status_code == 422

    def test_invalid_speaker_returns_422(self, client):
        cid = _create_conv(client)
        r = client.post(f"/api/v1/conversations/{cid}/analyse",
                        json={"text": "Hello.", "speaker": "Z"})
        assert r.status_code == 422

    def test_both_speakers_accepted(self, client):
        cid = _create_conv(client)
        for sp in ["A", "B", "system"]:
            r = client.post(f"/api/v1/conversations/{cid}/analyse",
                            json={"text": "Message.", "speaker": sp})
            assert r.status_code == 200


# ===========================================================================
# 11. Integration — Batch Analysis
# ===========================================================================

class TestBatchAnalysis:
    def test_creates_new_conversation(self, client):
        r = client.post("/api/v1/conversations/batch-analyse", json={
            "messages": [
                {"text": "Submit by 6 PM.", "speaker": "A"},
                {"text": "I'll send it soon.", "speaker": "B"},
            ]
        })
        assert r.status_code == 200
        d = r.json()
        assert "conversation_id" in d
        assert d["total_analysed"] == 2
        assert len(d["results"]) == 2

    def test_appends_to_existing(self, client):
        cid = _create_conv(client)
        client.post("/api/v1/conversations/batch-analyse", json={
            "conversation_id": cid,
            "messages": [
                {"text": "First.", "speaker": "A"},
                {"text": "Second.", "speaker": "B"},
            ]
        })
        assert client.get(f"/api/v1/conversations/{cid}").json()["message_count"] == 2

    def test_results_in_order(self, client):
        texts = [f"Message number {i}." for i in range(5)]
        r = client.post("/api/v1/conversations/batch-analyse", json={
            "messages": [{"text": t, "speaker": "A"} for t in texts]
        })
        cid = r.json()["conversation_id"]
        stored = [m["text"] for m in client.get(f"/api/v1/conversations/{cid}").json()["messages"]]
        assert stored == texts

    def test_counts_risk_levels(self, client):
        r = client.post("/api/v1/conversations/batch-analyse", json={
            "messages": [
                {"text": "Submit the report.", "speaker": "A"},
                {"text": "Maybe I'll do it soon.", "speaker": "B"},
            ]
        })
        d = r.json()
        assert d["high_risk_count"] + d["medium_risk_count"] <= d["total_analysed"]

    def test_empty_messages_returns_422(self, client):
        r = client.post("/api/v1/conversations/batch-analyse", json={"messages": []})
        assert r.status_code == 422

    def test_too_many_messages_returns_422(self, client):
        msgs = [{"text": f"m{i}", "speaker": "A"} for i in range(51)]
        r = client.post("/api/v1/conversations/batch-analyse", json={"messages": msgs})
        assert r.status_code == 422

    def test_batch_returns_rephrase_suggestions(self, client):
        r = client.post("/api/v1/conversations/batch-analyse", json={
            "messages": [{"text": "I'll finish soon maybe.", "speaker": "A"}]
        })
        results = r.json()["results"]
        assert len(results) == 1
        assert isinstance(results[0]["rephrase_suggestions"], list)


# ===========================================================================
# 12. Integration — Export
# ===========================================================================

class TestExport:
    def test_json_export_200(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "Export test message.")
        r = client.get(f"/api/v1/conversations/{cid}/export?format=json")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/json")
        d = r.json()
        assert d["conversation_id"] == cid
        assert d["total_messages"] == 1
        assert len(d["messages"]) == 1

    def test_csv_export_200(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "CSV test message.")
        r = client.get(f"/api/v1/conversations/{cid}/export?format=csv")
        assert r.status_code == 200
        assert "text/csv" in r.headers["content-type"]
        lines = r.text.strip().split("\n")
        assert len(lines) == 2  # header + 1 data row
        assert "sequence_num" in lines[0]
        assert "CSV test message." in lines[1]

    def test_export_nonexistent_returns_404(self, client):
        r = client.get("/api/v1/conversations/ghost/export?format=json")
        assert r.status_code == 404

    def test_invalid_format_returns_422(self, client):
        cid = _create_conv(client)
        r = client.get(f"/api/v1/conversations/{cid}/export?format=xml")
        assert r.status_code == 422

    def test_export_json_has_correct_fields(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "Check fields.")
        d = client.get(f"/api/v1/conversations/{cid}/export?format=json").json()
        msg = d["messages"][0]
        required = {"message_id", "sequence_num", "text", "speaker", "timestamp"}
        assert required.issubset(set(msg.keys()))

    def test_csv_has_all_columns(self, client):
        cid = _create_conv(client)
        _analyse(client, cid, "Column check.")
        r = client.get(f"/api/v1/conversations/{cid}/export?format=csv")
        header = r.text.strip().split("\n")[0]
        for col in ["sequence_num", "text", "speaker", "risk_level", "risk_score"]:
            assert col in header


# ===========================================================================
# 13. Integration — Authentication
# ===========================================================================

class TestAuthentication:
    def test_no_auth_when_api_key_empty(self, client):
        """When API_KEY is empty, all requests pass through."""
        r = client.post("/api/v1/conversations")
        assert r.status_code == 201

    def test_invalid_key_returns_401(self):
        os.environ["API_KEY"] = "secret-key-123"
        from app.core.config import settings as s
        s.API_KEY = "secret-key-123"
        try:
            from app.middleware.auth import APIKeyMiddleware
            from starlette.testclient import TestClient as StarletteClient
            from starlette.applications import Starlette
            from starlette.responses import PlainTextResponse
            from starlette.routing import Route

            async def dummy(req): return PlainTextResponse("ok")
            starlette_app = Starlette(routes=[Route("/test", dummy)])
            starlette_app.add_middleware(APIKeyMiddleware)
            with StarletteClient(starlette_app) as c:
                r = c.get("/test", headers={"X-API-Key": "wrong"})
                assert r.status_code == 401
                r2 = c.get("/test", headers={"X-API-Key": "secret-key-123"})
                assert r2.status_code == 200
        finally:
            s.API_KEY = ""
            os.environ["API_KEY"] = ""

    def test_health_exempt_from_auth(self, client):
        """Health endpoint always accessible without key."""
        r = client.get("/api/v1/health")
        assert r.status_code == 200

    def test_ws_key_check(self):
        from app.middleware.auth import verify_ws_api_key
        from app.core.config import settings as s
        s.API_KEY = ""
        assert verify_ws_api_key(None) is True
        assert verify_ws_api_key("anything") is True

        s.API_KEY = "mykey"
        assert verify_ws_api_key("mykey") is True
        assert verify_ws_api_key("wrong") is False
        assert verify_ws_api_key(None) is False
        s.API_KEY = ""


# ===========================================================================
# 14. Integration — WebSocket
# ===========================================================================

class TestWebSocket:
    def test_connect_nonexistent_conv_rejects(self, client):
        # Server accepts first (WebSocket protocol requires it), sends a
        # WSErrorEvent(code=4004), then closes the connection.
        import starlette.websockets
        with client.websocket_connect("/api/v1/ws/nonexistent-conv") as ws:
            event = ws.receive_json()
            assert event["event"] == "error"
            assert event["code"] == 4004
            with pytest.raises(starlette.websockets.WebSocketDisconnect):
                ws.receive_json()  # Server closed after error event

    def test_connect_valid_conv_sends_connected_event(self, client, mock_embedder):
        cid = _create_conv(client)
        with client.websocket_connect(f"/api/v1/ws/{cid}") as ws:
            event = ws.receive_json()
            assert event["event"] == "connected"
            assert event["conversation_id"] == cid

    def test_send_message_receives_analysis(self, client, mock_embedder):
        cid = _create_conv(client)
        with client.websocket_connect(f"/api/v1/ws/{cid}") as ws:
            ws.receive_json()  # connected event
            ws.send_text(json.dumps({"text": "Submit by 5 PM.", "speaker": "A"}))
            event = ws.receive_json()
            assert event["event"] == "analysis"
            data = event["data"]
            assert data["conversation_id"] == cid
            assert "risk_level" in data
            assert "ambiguity" in data
            assert "rephrase_suggestions" in data

    def test_invalid_json_sends_error_400(self, client, mock_embedder):
        cid = _create_conv(client)
        with client.websocket_connect(f"/api/v1/ws/{cid}") as ws:
            ws.receive_json()  # connected
            ws.send_text("not json {{{{")
            event = ws.receive_json()
            assert event["event"] == "error"
            assert event["code"] == 400

    def test_empty_text_sends_error_422(self, client, mock_embedder):
        cid = _create_conv(client)
        with client.websocket_connect(f"/api/v1/ws/{cid}") as ws:
            ws.receive_json()  # connected
            ws.send_text(json.dumps({"text": "", "speaker": "A"}))
            event = ws.receive_json()
            assert event["event"] == "error"
            assert event["code"] == 422

    def test_multiple_messages_sequential(self, client, mock_embedder):
        cid = _create_conv(client)
        with client.websocket_connect(f"/api/v1/ws/{cid}") as ws:
            ws.receive_json()  # connected
            for text in ["First.", "Second.", "Third."]:
                ws.send_text(json.dumps({"text": text, "speaker": "A"}))
                event = ws.receive_json()
                assert event["event"] == "analysis"
        # Verify all stored
        assert client.get(f"/api/v1/conversations/{cid}").json()["message_count"] == 3

    def test_ws_messages_appear_in_rest_history(self, client, mock_embedder):
        cid = _create_conv(client)
        with client.websocket_connect(f"/api/v1/ws/{cid}") as ws:
            ws.receive_json()
            ws.send_text(json.dumps({"text": "WS message.", "speaker": "B"}))
            ws.receive_json()
        detail = client.get(f"/api/v1/conversations/{cid}").json()
        assert detail["messages"][0]["text"] == "WS message."
        assert detail["messages"][0]["speaker"] == "B"
