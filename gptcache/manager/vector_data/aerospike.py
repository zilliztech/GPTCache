import heapq

import numpy as np

from gptcache.manager.scalar_data.aerospike_storage import (
    AerospikeStorage, AerospikeStorageError, _id, _integer, _json,
)
from gptcache.manager.vector_data.base import VectorBase, VectorData
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation


_MAX_FLOAT32_DIMENSION = 65536
_NATIVE_TOP_K_LIMIT = 1000
_METRIC_NAMES = {
    "L2": "EUCLIDEAN_SQUARED",
    "cosine": "COSINE_SIMILARITY",
    "inner_product": "DOT_PRODUCT",
}


class AerospikeVectorStore(VectorBase):
    """Native VECTOR storage with exact, server-side scan-and-rank Top-K search.

    L2 results are squared distances, cosine results are cosine distances, and
    inner-product results are negated similarities. All are ordered closest first.
    A supplied scalar_storage shares its connection without transferring ownership.
    """

    def __init__(self, *, dimension, top_k=1, metric="L2", scalar_storage=None,
                 cluster_definition=None, namespace=None, cache_scope=None, behavior=None):
        self.dimension = _integer(dimension, 1, public=True)
        if self.dimension > _MAX_FLOAT32_DIMENSION:
            raise ValueError("FLOAT32 vector dimension must not exceed 65536")
        self.top_k = _integer(top_k, 1, public=True)
        if not isinstance(metric, str) or metric not in _METRIC_NAMES:
            raise ValueError("metric must be L2, cosine or inner_product")
        self.metric = metric
        self._closed = False
        self._owns_storage = scalar_storage is None
        if scalar_storage is not None:
            if not isinstance(scalar_storage, AerospikeStorage):
                raise TypeError("scalar_storage must be an AerospikeStorage")
            if any(value is not None for value in (
                    cluster_definition, namespace, cache_scope, behavior)):
                raise ValueError("Connection options cannot accompany scalar_storage")
            self._storage = scalar_storage
        else:
            self._storage = AerospikeStorage(
                cluster_definition=cluster_definition, namespace=namespace,
                cache_scope=cache_scope, behavior=behavior)
        try:
            self._storage._open()
            self._sdk = self._storage._sdk
            self._check_capabilities()
            if self._owns_storage:
                self._storage._configuration()
            else:
                self._storage._ready()
            self._dataset = self._sdk.DataSet.of(self._storage.namespace, "gptc_v")
            self._manifest = self._storage._dataset("root").id(_json(
                ["gptc", 1, self._storage.cache_scope, "vmeta"]))
        except BaseException as exc:
            if self._owns_storage:
                try:
                    self.close()
                except BaseException:
                    raise exc
            raise

    def validate_cache_evaluation(self, evaluation):
        """Require an explicit compatible evaluator for non-L2 cache search."""
        # KReciprocalEvaluation also assumes L2 and inherits this evaluator.
        if self.metric != "L2" and isinstance(evaluation, SearchDistanceEvaluation):
            raise ValueError(
                f"Aerospike metric {self.metric!r} is incompatible with "
                f"{type(evaluation).__name__}; use metric='L2' or supply an explicit "
                "evaluator compatible with the metric's scores or embeddings."
            )

    def _check_capabilities(self):
        cluster = self._storage._cluster
        supports_vector = getattr(cluster, "supports_vector", None)
        supports_top_k = getattr(cluster, "supports_query_top_k", None)
        if (not callable(supports_vector) or not callable(supports_top_k)
                or not hasattr(self._sdk, "VectorDistanceMetric")):
            raise AerospikeStorageError(
                "Aerospike vector storage requires aerospike-sdk==1.1.0; "
                "install GPTCache with its 'aerospike' extra")
        vector_supported = supports_vector()
        top_k_supported = supports_top_k()
        if not vector_supported or not top_k_supported:
            raise AerospikeStorageError(
                "Aerospike vector storage requires VECTOR and Top-K support on every node "
                "(Aerospike Server 8.2.1 or later)")

    def _open(self):
        if self._closed:
            raise RuntimeError("Aerospike vector storage is closed")
        self._storage._open()

    def _vector(self, data):
        array = np.asarray(data)
        if array.ndim != 1 or array.size != self.dimension or array.dtype.kind not in "biuf":
            raise ValueError("Embedding must be a numeric vector of the configured dimension")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.ascontiguousarray(array, dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError("Embedding must be finite and representable as float32")
        if self.metric == "cosine" and not np.any(array):
            raise ValueError("Cosine distance is undefined for a zero vector")
        return self._sdk.Vector(array)

    def _key(self, identity):
        return self._dataset.id(_json(["gptc", 1, self._storage.cache_scope, "v", identity]))

    def _schema(self):
        storage = self._storage
        expected = dict(fmt=1, scope=storage.cache_scope, dim=self.dimension)
        row, status = storage._point(storage._query(self._manifest), self._manifest)
        if status == "missing":
            _, status = storage._point(
                storage._write("insert", self._manifest).put(expected), self._manifest)
            if status == "ok":
                return
            row, status = storage._point(storage._query(self._manifest), self._manifest)
        if (status != "ok" or row.record is None or row.record.ttl is not None
                or row.record.bins != expected
                or type(row.record.bins.get("fmt")) is not int
                or type(row.record.bins.get("dim")) is not int):
            raise AerospikeStorageError("Vector scope has an incompatible schema or dimension")

    def _bins(self, row, identity):
        storage = self._storage
        storage._physical(row.key, self._key(identity))
        if row.record is None or row.record.ttl is not None:
            raise AerospikeStorageError("Invalid vector retention metadata")
        bins = row.record.bins
        if (set(bins) != {"fmt", "scope", "qid", "dim", "vec"}
                or _integer(bins["fmt"]) != 1 or bins["scope"] != storage.cache_scope
                or _integer(bins["qid"], 1) != identity
                or _integer(bins["dim"], 1) != self.dimension):
            raise AerospikeStorageError("Invalid vector record")
        return bins

    def mul_add(self, datas):
        self._open()
        prepared = []
        for data in datas:
            if not isinstance(data, VectorData):
                raise ValueError("Expected VectorData")
            prepared.append((_id(data.id), self._vector(data.data)))
        if len({identity for identity, _ in prepared}) != len(prepared):
            raise ValueError("Duplicate vector IDs in one batch")
        if not prepared:
            return
        storage = self._storage
        def write():
            self._schema()
            builder = None
            keys = []
            for identity, vector in prepared:
                key = self._key(identity)
                keys.append(key)
                builder = (storage._write("upsert", key) if builder is None else
                           builder.upsert(key).never_expire())
                builder = builder.put(dict(fmt=1, scope=storage.cache_scope,
                                           qid=identity, dim=self.dimension, vec=vector))
            results = storage._batch(builder, keys)
            for result in results:
                if isinstance(result, Exception):
                    raise result
                if result[1] != "ok":
                    raise AerospikeStorageError("Vector batch write rejected")
        storage._run_atomic(write)

    def search(self, data, top_k=-1):
        self._open()
        limit = _integer(top_k, -1, public=True)
        if limit == -1:
            limit = self.top_k
        vector = self._vector(data)
        if not limit:
            return []
        self._schema()
        storage = self._storage
        exp = self._sdk.Exp
        metric = getattr(self._sdk.VectorDistanceMetric, _METRIC_NAMES[self.metric])
        distance = exp.vector_distance(metric, vector, exp.vector_bin("vec"))
        query = storage._session.query(self._dataset).with_txn(None).where(
            storage._eq("scope", storage.cache_scope))
        # Preserve rows with unknown distances so the projection check fails closed.
        query = query.bin("d").select_from(distance, ignore_eval_failure=True)
        for name in ("qid", "fmt", "dim", "scope"):
            query = query.bin(name).get()
        if limit <= _NATIVE_TOP_K_LIMIT:
            query = query.order_by(
                "d", self._sdk.BinDataType.DOUBLE, metric.nearest_order,
            ).then_order_by(
                "qid", self._sdk.BinDataType.INTEGER, self._sdk.Order.ASC,
            ).top_k(limit)
        rows = query.execute(on_error=self._sdk.ErrorStrategy.IN_STREAM)
        result = {}
        try:
            for row in rows:
                if storage._status(row) != "ok" or row.record is None or row.record.ttl is not None:
                    raise AerospikeStorageError("Vector query failed")
                bins = row.record.bins
                if (set(bins) != {"d", "qid", "fmt", "dim", "scope"}
                        or _integer(bins["fmt"]) != 1
                        or _integer(bins["dim"], 1) != self.dimension
                        or bins["scope"] != storage.cache_scope
                        or type(bins["d"]) not in (int, float) or not np.isfinite(bins["d"])):
                    raise AerospikeStorageError("Invalid vector search projection")
                identity = _integer(bins["qid"], 1)
                storage._physical(row.key, self._key(identity))
                score = float(bins["d"])
                if identity in result:
                    raise AerospikeStorageError("Duplicate vector search result")
                result[identity] = score if self.metric == "L2" else -score
        finally:
            rows.close()
        ranked = heapq.nsmallest(limit, ((rank, identity) for identity, rank in result.items()))
        if self.metric == "cosine":
            # Convert only after ranking: distinct similarities can round to the same distance.
            return [(1.0 + rank, identity) for rank, identity in ranked]
        return ranked

    def delete(self, ids):
        self._open()
        identities = list(dict.fromkeys(_id(identity) for identity in ids))
        if not identities:
            return True
        storage = self._storage
        keys = [self._key(identity) for identity in identities]
        def delete():
            self._schema()
            target = keys[0] if len(keys) == 1 else keys
            results = storage._batch(storage._query(target), keys)
            builder, present = None, []
            for identity, key, result in zip(identities, keys, results):
                if isinstance(result, Exception):
                    raise result
                row, status = result
                if status == "missing":
                    continue
                if status != "ok":
                    raise AerospikeStorageError("Vector delete read rejected")
                self._bins(row, identity)
                present.append(key)
                builder = (storage._write("update", key) if builder is None else
                           builder.update(key).never_expire())
                builder = builder.ensure_generation_is(
                    _integer(row.record.generation, 0)).with_durable_delete().delete_record()
            if present:
                for result in storage._batch(builder, present):
                    if isinstance(result, Exception):
                        raise result
                    if result[1] != "ok":
                        raise AerospikeStorageError("Vector delete rejected")
        storage._run_atomic(delete)
        return True

    def get_embeddings(self, data_id):
        self._open()
        identity = _id(data_id)
        self._schema()
        storage = self._storage
        key = self._key(identity)
        row, status = storage._point(storage._query(key), key)
        if status == "missing":
            return None
        if status != "ok":
            raise AerospikeStorageError("Vector read rejected")
        vector = self._bins(row, identity)["vec"]
        if not isinstance(vector, self._sdk.Vector):
            raise AerospikeStorageError("Embedding is not a native VECTOR")
        if vector.element_type != self._sdk.VectorElementType.FLOAT32:
            raise AerospikeStorageError("Stored VECTOR must have FLOAT32 elements")
        array = np.asarray(vector)
        if (array.dtype != np.float32 or array.shape != (self.dimension,)
                or not np.isfinite(array).all()
                or (self.metric == "cosine" and not np.any(array))):
            raise AerospikeStorageError("Invalid stored FLOAT32 embedding")
        return array.copy()

    def update_embeddings(self, data_id, emb):
        self.mul_add([VectorData(_id(data_id), emb)])

    def rebuild(self, ids=None):
        self._open()
        return True

    def flush(self):
        self._open()

    def close(self):
        if not self._closed:
            self._closed = True
            if self._owns_storage:
                self._storage.close()
