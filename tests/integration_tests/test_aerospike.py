"""Live Aerospike integration tests for explicitly owned deployments."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import uuid

import numpy as np
import pytest


@pytest.fixture
def sc_storage(request):
    path = os.environ.get("GPTCACHE_AEROSPIKE_SC_TEST_CONFIG")
    if not path:
        if request.config.getoption("--aerospike-mandatory-live"):
            pytest.fail("Supply GPTCACHE_AEROSPIKE_SC_TEST_CONFIG for an owned SC test server")
        pytest.skip("No explicitly configured SC test server")
    if importlib.util.find_spec("aerospike_sdk") is None:
        if request.config.getoption("--aerospike-mandatory-live"):
            pytest.fail("Mandatory SC tests require the optional aerospike-sdk")
        pytest.skip("Optional aerospike-sdk is not installed")
    from aerospike_sdk.sync import ClusterDefinition
    from gptcache.manager import CacheBase

    config = json.loads(Path(path).read_text())
    storage = CacheBase(
        "aerospike", cluster_definition=ClusterDefinition(config["host"], config["port"]),
        namespace=config["namespace"], cache_scope="sc_test_" + uuid.uuid4().hex,
    )
    try:
        storage.create()
        assert storage._sc, "This suite requires an SC namespace with MRT"
        yield storage, config, storage._caller
    finally:
        storage.close()


class TestSCVector:
    """Strong-consistency, transaction, and native-vector cases."""

    def test_sc_self_initialization_reopen_and_atomic_initial_sessions(self, sc_storage):
        from aerospike_sdk.sync import ClusterDefinition
        from gptcache.manager import CacheBase
        from gptcache.manager.scalar_data.base import CacheData

        storage, config, behavior = sc_storage
        ids = storage.batch_insert([
            CacheData("first", "a", session_id="chat"),
            CacheData("second", "b", session_id="chat"),
        ])
        assert ids == [1, 2]
        other = CacheBase(
            "aerospike", cluster_definition=ClusterDefinition(config["host"], config["port"]),
            namespace=config["namespace"], cache_scope=storage.cache_scope, behavior=behavior)
        try:
            assert other.count() == 2
            assert other._boot == storage._boot
            assert sorted(row.question_id for row in other.list_sessions("chat")) == ids
            assert other.batch_insert([CacheData("third", "c")]) == [3]
        finally:
            other.close()


    @pytest.mark.parametrize("failure", ["payload", "initial_session"])
    def test_sc_batch_failure_rolls_back_questions_sessions_and_allocators(self, sc_storage, failure):
        from gptcache.manager.scalar_data.aerospike_storage import AerospikeStorageError
        from gptcache.manager.scalar_data.base import CacheData

        storage, _, _ = sc_storage
        oversized = "x" * (9 * 1024 * 1024)
        data = (CacheData(oversized, "a") if failure == "payload" else
                CacheData("second", "a", session_id=oversized))
        with pytest.raises(AerospikeStorageError):
            storage.batch_insert([CacheData("first", "a", session_id="chat"), data])
        assert storage.count(is_all=True) == 0
        assert storage.list_sessions() == []
        assert storage._read("qid")[1]["hi"] == 0
        assert storage._read("sid")[1]["hi"] == 0
        assert storage.batch_insert([CacheData("after abort", "a", session_id="chat")]) == [1]


    def test_sc_purge_rolls_back_the_whole_call(self, sc_storage, monkeypatch):
        from gptcache.manager.scalar_data.aerospike_storage import AerospikeStorageError
        from gptcache.manager.scalar_data.base import CacheData

        storage, _, _ = sc_storage
        ids = storage.batch_insert([
            CacheData("first", "a", session_id="chat"),
            CacheData("second", "b", session_id="chat")])
        storage.mark_deleted(ids)
        original = storage._purge_parent
        calls = []

        def fail_second(qid):
            calls.append(qid)
            if len(calls) == 2:
                raise AerospikeStorageError("injected second-parent failure")
            original(qid)

        monkeypatch.setattr(storage, "_purge_parent", fail_second)
        with pytest.raises(AerospikeStorageError):
            storage.clear_deleted_data()
        assert len(calls) == 2
        assert set(storage.get_ids(deleted=True)) == set(ids)
        assert len(storage.list_sessions("chat")) == 2
        monkeypatch.setattr(storage, "_purge_parent", original)
        storage.clear_deleted_data()
        assert storage.count(is_all=True) == 0
        assert storage.list_sessions() == []


    @pytest.mark.parametrize("metric", ["L2", "cosine", "inner_product"])
    def test_native_vector_top_k_matches_numpy_and_supports_lifecycle(self, sc_storage, metric):
        from gptcache.manager import VectorBase
        from gptcache.manager.vector_data.base import VectorData

        storage, _, _ = sc_storage
        vector = VectorBase("aerospike", scalar_storage=storage, dimension=3, top_k=3, metric=metric)
        embeddings = np.array([[1, 2, 3], [2, 1, 0], [-1, 1, 2], [4, 2, 1]], dtype=np.float32)
        query = np.array([1, 2, 3], dtype=np.float32)
        try:
            vector.mul_add([VectorData(i + 1, row) for i, row in enumerate(embeddings)])
            if metric == "L2":
                expected = ((embeddings - query) ** 2).sum(axis=1)
            elif metric == "cosine":
                expected = 1 - embeddings @ query / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query))
            else:
                expected = -(embeddings @ query)
            actual = vector.search(query)
            ordered = sorted((float(score), i + 1) for i, score in enumerate(expected))[:3]
            assert [identity for _, identity in actual] == [identity for _, identity in ordered]
            np.testing.assert_allclose([score for score, _ in actual], [score for score, _ in ordered], atol=1e-6)
            returned = vector.get_embeddings(2)
            assert returned.dtype == np.float32 and returned.flags.writeable
            np.testing.assert_array_equal(returned, embeddings[1])
            returned[0] = 42
            np.testing.assert_array_equal(vector.get_embeddings(2), embeddings[1])
            assert vector.get_embeddings(999) is None
            assert vector.delete([2, 999]) is True
            assert vector.delete([2]) is True
            assert vector.get_embeddings(2) is None
            vector.update_embeddings(1, np.array([3, 2, 1], dtype=np.float32))
            np.testing.assert_array_equal(vector.get_embeddings(1), [3, 2, 1])
            assert vector.rebuild() is True
            vector.flush()
        finally:
            vector.close()
        assert not storage._closed


    def test_vector_exact_ties_at_native_cutoff_and_in_fallback(self, sc_storage):
        from gptcache.manager import VectorBase
        from gptcache.manager.vector_data.base import VectorData

        storage, _, _ = sc_storage
        vector = VectorBase("aerospike", scalar_storage=storage, dimension=3)
        embedding = np.array([1, 0, 0], dtype=np.float32)
        try:
            vector.mul_add([VectorData(qid, embedding) for qid in range(1003, 0, -1)])
            for limit in (1, 1000, 1001):
                assert vector.search(embedding, top_k=limit) == [
                    (0.0, qid) for qid in range(1, limit + 1)]
        finally:
            vector.close()


    def test_vector_scope_isolation_dimension_validation_and_standalone_reopen(self, sc_storage):
        from aerospike_sdk.sync import ClusterDefinition
        from gptcache.manager import VectorBase
        from gptcache.manager.scalar_data.aerospike_storage import AerospikeStorageError
        from gptcache.manager.vector_data.base import VectorData

        storage, config, behavior = sc_storage
        params = dict(cluster_definition=ClusterDefinition(config["host"], config["port"]),
                      namespace=config["namespace"], behavior=behavior, dimension=3)
        vector = VectorBase("aerospike", cache_scope=storage.cache_scope, **params)
        vector.mul_add([VectorData(1, np.array([1, 2, 3]))])
        vector.close()
        with pytest.raises(RuntimeError):
            vector.search(np.ones(3))
        reopened = VectorBase("aerospike", scalar_storage=storage, dimension=3)
        isolated = VectorBase("aerospike", cache_scope=storage.cache_scope + "_other", **params)
        mismatch = VectorBase("aerospike", scalar_storage=storage, dimension=2)
        try:
            assert reopened.search(np.array([1, 2, 3])) == [(0.0, 1)]
            assert isolated.search(np.array([1, 2, 3])) == []
            with pytest.raises(AerospikeStorageError):
                mismatch.mul_add([VectorData(1, np.ones(2))])
            np.testing.assert_array_equal(reopened.get_embeddings(1), [1, 2, 3])
        finally:
            reopened.close()
            isolated.close()
            mismatch.close()


    def test_data_manager_roundtrip_uses_both_aerospike_backends(self, sc_storage):
        from gptcache.manager import VectorBase, get_data_manager

        storage, _, _ = sc_storage
        vector = VectorBase("aerospike", scalar_storage=storage, dimension=3)
        try:
            manager = get_data_manager(storage, vector)
            embedding = np.array([1, 2, 3], dtype=np.float32)
            manager.save("question", "answer", embedding)
            result = manager.search(embedding)[0]
            assert result[0] == pytest.approx(0, abs=1e-6)
            assert manager.get_scalar_data(result).answers[0].answer == "answer"
            manager.flush()
        finally:
            vector.close()


class TestAPOperator:
    """Recovery smoke test for an explicitly enrolled AP deployment."""

    def test_operator_recovers_crashed_admitted_writer(self, aerospike_initialized, aerospike_worker, tmp_path):
        config = aerospike_initialized
        scope, other = [row["cache_scope"] for row in config["scopes"]]
        own = aerospike_worker(scope, "seed")
        foreign = aerospike_worker(other, "seed")
        marker = str(tmp_path / "admitted")
        with ThreadPoolExecutor(max_workers=1) as pool:
            writer = pool.submit(aerospike_worker, scope, "pause", qid=own["qid"],
                                 marker=marker, expect_killed=True)
            aerospike_worker(scope, "mark", qid=own["qid"], marker=marker)
            assert not writer.done(), "Writer exited before the operator could recover it"
            result = config["operator"].recover_session_purge(
                namespace=config["scopes"][0]["namespace"], cache_scope=scope, qids=[own["qid"]])
            assert result["status"] == "OK"
            assert result["results"] == [{"qid": own["qid"], "status": "PURGED"}]
            writer.result()

        assert config["operator"].finish_maintenance()["status"] == "PUBLIC"
        assert aerospike_worker(scope, "inspect", **own) == {
            "state": None, "sessions": [], "child_present": False,
        }
        assert aerospike_worker(other, "inspect", **foreign) == {
            "state": 0, "sessions": [foreign["sid"]], "child_present": True,
        }
