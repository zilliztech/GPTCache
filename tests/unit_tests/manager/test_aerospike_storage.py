"""Offline plumbing tests: source-shaped SDK doubles are not live evidence."""

import ast
from collections import deque
from dataclasses import dataclass, fields, replace
from datetime import timedelta
from enum import Enum
import hashlib
import importlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import textwrap
import types
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def no_network_or_installs(monkeypatch):
    # Host imports have auto-install paths; fail before any subprocess can run.
    monkeypatch.setattr(subprocess, "check_call", Mock(side_effect=AssertionError("installer")))
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("network")))


@pytest.fixture
def sdk(monkeypatch):
    if sys.version_info < (3, 11):
        pytest.skip("Optional Aerospike runtime tests require Python >=3.11")

    class ClusterDefinition:
        def __init__(self):
            self.cluster = types.SimpleNamespace(
                create_session=Mock(return_value=object()), close=Mock()
            )
            self.connect = Mock(return_value=self.cluster)

    package = types.ModuleType("aerospike_sdk")
    package.__path__ = []
    sync = types.ModuleType("aerospike_sdk.sync")
    sync.ClusterDefinition = ClusterDefinition
    monkeypatch.setitem(sys.modules, "aerospike_sdk", package)
    monkeypatch.setitem(sys.modules, "aerospike_sdk.sync", sync)
    _install_sdk_policy(monkeypatch)
    definition = ClusterDefinition()
    session = Session(Behavior.DEFAULT)
    definition.cluster.create_session.return_value = session

    def create_session(behavior=None):
        session.behavior = behavior if behavior is not None else Behavior.DEFAULT
        return session

    definition.cluster.create_session.side_effect = create_session
    return definition


def select(builder, **kwargs):
    from gptcache.manager import CacheBase

    return CacheBase(
        "aerospike", cluster_definition=builder,
        namespace=kwargs.pop("namespace", "explicit-ns"),
        cache_scope=kwargs.pop("cache_scope", "explicit-scope"), **kwargs
    )


SUBPROCESS_GUARD = """
import importlib.abc
import socket
import subprocess
import sys
import types
import platform
platform.uname()
def forbidden(*args, **kwargs):
    raise AssertionError("network or runtime installation attempted")
subprocess.check_call = forbidden
subprocess.Popen = forbidden
socket.socket.connect = forbidden
attempts = []
class BlockSDK(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "aerospike_sdk" or fullname.startswith("aerospike_sdk."):
            attempts.append(fullname)
            raise ModuleNotFoundError("blocked SDK", name="aerospike_sdk")
sys.meta_path.insert(0, BlockSDK())
"""


def fresh_process(code):
    result = subprocess.run(
        [sys.executable, "-c", SUBPROCESS_GUARD + textwrap.dedent(code)],
        cwd=str(Path(__file__).resolve().parents[3]),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class TestOptionalSelection:
    def test_fresh_core_and_other_selection_do_not_load_sdk(self):
        fresh_process("""
            import gptcache
            from gptcache.manager import CacheBase
            from gptcache.manager.vector_data.aerospike import AerospikeVectorStore
            storage = CacheBase("sqlite", sql_url="sqlite:///:memory:")
            storage.create()
            assert storage.count() == 0
            storage.close()
            assert not attempts
            assert not any(n.startswith("aerospike_sdk") for n in sys.modules)
        """)

    @pytest.mark.skipif(sys.version_info < (3, 11), reason="Optional SDK requires Python >=3.11")
    def test_fresh_missing_sdk_is_actionable_without_installer(self):
        fresh_process("""
            from gptcache.manager import CacheBase
            try:
                CacheBase("aerospike", cluster_definition=object(),
                          namespace="n", cache_scope="s")
            except ModuleNotFoundError as exc:
                assert exc.name == "aerospike_sdk"
                assert "'aerospike' extra" in str(exc)
                assert isinstance(exc.__cause__, ModuleNotFoundError)
            else:
                raise AssertionError("missing SDK accepted")
            assert attempts == ["aerospike_sdk"]
        """)

    def test_simulated_floor_rejects_before_sdk_import(self):
        fresh_process("""
            from gptcache.manager import CacheBase
            sys.version_info = (3, 10, 0)
            try:
                CacheBase("aerospike", cluster_definition=object(),
                          namespace="n", cache_scope="s")
            except RuntimeError as exc:
                assert "Python >=3.11" in str(exc)
            else:
                raise AssertionError("unsupported runtime accepted")
            assert not attempts
        """)

    def test_python38_grammar_only_and_unchanged_packaging_floor(self):
        root = Path(__file__).resolve().parents[3]
        for relative in (
            "gptcache/manager/scalar_data/manager.py",
            "gptcache/manager/scalar_data/aerospike_storage.py",
            "gptcache/manager/vector_data/manager.py",
            "gptcache/manager/vector_data/aerospike.py",
        ):
            ast.parse((root / relative).read_text(), feature_version=(3, 8))
        tree = ast.parse((root / "setup.py").read_text())
        floors = [
            keyword.value.value for node in ast.walk(tree) if isinstance(node, ast.Call)
            for keyword in node.keywords if keyword.arg == "python_requires"
        ]
        assert floors == [">=3.8.1"]


class TestLifecycleTracer:
    def test_connect_session_and_owned_close(self, sdk):
        storage = select(sdk)
        assert storage.namespace == "explicit-ns"
        assert storage.cache_scope == "explicit-scope"
        assert storage._cluster is sdk.cluster
        assert storage._session is sdk.cluster.create_session.return_value
        sdk.connect.assert_called_once_with()
        sdk.cluster.create_session.assert_called_once_with(storage._behavior)
        assert storage._session.behavior is storage._behavior
        assert storage._caller.parent is Behavior.DEFAULT
        sdk.cluster.close.assert_not_called()
        storage.close()
        storage.close()
        sdk.cluster.close.assert_called_once_with()

    def test_cleanup_failure_preserves_original_initialization_cause(self, sdk):
        cause = ValueError("original cause")
        error = RuntimeError("session failed")
        cleanup = RuntimeError("cleanup failed")

        def fail(behavior):
            raise error from cause

        sdk.cluster.create_session.side_effect = fail
        sdk.cluster.close.side_effect = cleanup
        with pytest.raises(RuntimeError) as caught:
            select(sdk)
        assert caught.value is error
        assert caught.value.__cause__ is cause
        assert caught.value.__context__ is cleanup

class Kind(Enum):
    READ = "read"
    WRITE_RETRYABLE = "write_retryable"
    WRITE_NON_RETRYABLE = "write_non_retryable"


class Shape(Enum):
    POINT = "point"
    BATCH = "batch"
    QUERY = "query"


class Mode(Enum):
    AP = "ap"
    SC = "sc"


@dataclass(frozen=True)
class Settings:
    total_timeout: object = None
    socket_timeout: object = None
    max_retries: object = None
    retry_delay: object = None
    read_touch_ttl_percent: object = None
    allow_scans_with_where: object = None
    timeout_delay: object = None
    replica: object = None
    durable_delete: object = None


class Behavior:
    def __init__(self, parent=None, patches=None):
        self.parent = parent
        self.patches = patches or {}
        self.calls = []

    def derive_with_changes(self, name, **patches):
        self.calls.append((name, patches))
        return Behavior(self, patches)

    def get_settings(self, kind, shape, mode):
        if self.parent is None:
            return Settings(timedelta(milliseconds=2300), timedelta(milliseconds=900), 2,
                            timedelta(milliseconds=11), 50, False,
                            timedelta(milliseconds=37), "caller-consistency", False)
        base = self.parent.get_settings(kind, shape, mode)
        scopes = ["reads"] if kind == Kind.READ else ["writes"]
        if kind == Kind.READ and shape == Shape.QUERY:
            scopes.append("reads_query")
        for scope in scopes:
            patch = self.patches.get(scope, Settings())
            base = replace(base, **{f.name: getattr(patch, f.name) for f in fields(Settings)
                                    if getattr(patch, f.name) is not None})
        return base


Behavior.DEFAULT = Behavior()


@dataclass(frozen=True)
class Key:
    namespace: str
    set_name: str
    value: object

    @property
    def digest(self):
        return hashlib.sha256((self.namespace + self.set_name + str(self.value)).encode()).digest()


class DataSet:
    def __init__(self, namespace, set_name):
        self.namespace, self.set_name = namespace, set_name

    @classmethod
    def of(cls, namespace, set_name):
        return cls(namespace, set_name)

    def id(self, value):
        return Key(self.namespace, self.set_name, value)


class Exp:
    @staticmethod
    def int_bin(name):
        return ("int_bin", name)

    @staticmethod
    def string_bin(name):
        return ("string_bin", name)

    @staticmethod
    def int_val(value):
        assert type(value) is int
        return ("int_val", value)

    @staticmethod
    def string_val(value):
        assert type(value) is str
        return ("string_val", value)

    @staticmethod
    def eq(left, right):
        return ("eq", left, right)

    @staticmethod
    def ge(left, right):
        return ("ge", left, right)

    @staticmethod
    def le(left, right):
        return ("le", left, right)

    @staticmethod
    def and_(terms):
        assert type(terms) is list
        assert len(terms) >= 2, "Server AND requires at least two operands"
        return ("and", terms)

    @staticmethod
    def or_(terms):
        assert type(terms) is list
        return ("or", terms)


class Code(Enum):
    OK = 0
    KEY_NOT_FOUND_ERROR = 2
    GENERATION_ERROR = 3
    PARAMETER_ERROR = 4
    KEY_EXISTS_ERROR = 5
    SERVER_MEM_ERROR = 8
    TIMEOUT = 9
    RECORD_TOO_BIG = 13
    KEY_BUSY = 14
    FAIL_FORBIDDEN = 22
    FILTERED_OUT = 27
    MRT_BLOCKED = 120
    MRT_VERSION_MISMATCH = 121


class SDKError(Exception):
    def __init__(self, result_code, in_doubt=False):
        self.result_code, self.in_doubt = Code(result_code), in_doubt


class NotFound(SDKError):
    pass


class Filtered(SDKError):
    pass


class Exists(SDKError):
    pass


@dataclass
class Record:
    bins: dict
    ttl: object = None
    generation: int = 7
    slots: tuple = ()


@dataclass
class Row:
    key: Key
    record: object = None
    result_code: object = Code.OK
    in_doubt: bool = False
    index: int = -1
    exception: object = None

    def __post_init__(self):
        self.result_code = Code(self.result_code)

    @property
    def is_ok(self):
        return self.result_code == Code.OK and self.exception is None

    def operation_result(self, index):
        if self.record is None or index >= len(self.record.slots):
            return None
        return self.record.slots[index]


class Fluent:
    """Only inspected public builder methods, with exact list/flag signatures."""

    def __init__(self, session, target, behavior):
        self.session = session
        self.target = target
        self.behavior = behavior
        self.calls = []

    def _call(self, name, *args):
        self.calls.append((name, args))
        return self

    def with_txn(self, txn):
        assert txn is None
        return self._call("with_txn", txn)

    def insert(self, key):
        return self._call("insert", key)

    def update(self, key):
        return self._call("update", key)

    def where(self, expression):
        assert type(expression) is tuple
        return self._call("where", expression)

    def bins(self, names):
        assert type(names) is list
        return self._call("bins", names)

    def get(self, name):
        return self._call("get", name)

    def put(self, values):
        assert type(values) is dict
        return self._call("put", values.copy())

    def add(self, name, amount):
        return self._call("add", name, amount)

    def never_expire(self):
        return self._call("never_expire")

    def include_missing_keys(self):
        return self._call("include_missing_keys")

    def fail_on_filtered_out(self):
        return self._call("fail_on_filtered_out")

    def with_durable_delete(self):
        return self._call("with_durable_delete")

    def delete_record(self):
        return self._call("delete_record")

    def ensure_generation_is(self, value):
        return self._call("ensure_generation_is", value)

    def execute(self, *, on_error):
        assert on_error == "IN_STREAM"
        self.session.executed.append(self)
        if not self.session.results:
            raise AssertionError("Unexpected SDK command: " + str([name for name, _ in self.calls]))
        result = self.session.results.popleft()
        if isinstance(result, Exception):
            raise result
        return iter(result)


class Session:
    """Common public factory signatures, deliberately no keyless/keyword query."""

    def __init__(self, behavior):
        self.behavior = behavior
        self.results, self.executed = deque(), []
        self.configuration = Info()

    def query(self, target, /, *keys):
        assert isinstance(target, (Key, DataSet))
        assert not keys
        return Fluent(self, target, self.behavior)

    def insert(self, key, /):
        assert isinstance(key, Key)
        return Fluent(self, None, self.behavior).insert(key)

    def update(self, key, /):
        assert isinstance(key, Key)
        return Fluent(self, None, self.behavior).update(key)

    def info(self):
        return self.configuration


class Info:
    def __init__(self):
        self.values = {
            "node": {"n": {"node": "NODE1"}},
            "statistics": {"n": {"statistics": "cluster_size=1;objects=0"}},
            "get-config:context=namespace;id=explicit-ns": {
                "n": {"get-config:context=namespace;id=explicit-ns":
                      "default-read-touch-ttl-pct=0;strong-consistency=false"}},
            "sets/explicit-ns": {"n": {"sets/explicit-ns": ""}},
        }
        self.calls = []

    def info_on_all_nodes(self, command):
        self.calls.append(command)
        return self.values[command]


def _install_sdk_policy(monkeypatch):
    monkeypatch.setattr(Behavior, "DEFAULT", Behavior())
    module = importlib.import_module("gptcache.manager.scalar_data.aerospike_storage")
    package = sys.modules["aerospike_sdk"]
    package.__file__ = __file__
    package.DataSet, package.Exp = DataSet, Exp
    package.ErrorStrategy = types.SimpleNamespace(IN_STREAM="IN_STREAM")
    package.ResultCode = Code
    package.RecordNotFoundError, package.FilteredOutError, package.RecordExistsError = NotFound, Filtered, Exists
    package.AerospikeError = SDKError
    transport = types.ModuleType("aerospike_async")
    transport.__file__ = __file__
    transport.Key, transport.FilterExpression = Key, Exp
    transport.AbortStatus = Enum("AbortStatus", "OK ALREADY_ABORTED ROLL_BACK_ABANDONED CLOSE_ABANDONED")
    transport.CommitStatus = Enum("CommitStatus", "OK ALREADY_COMMITTED ROLL_FORWARD_ABANDONED CLOSE_ABANDONED")
    monkeypatch.setitem(sys.modules, "aerospike_async", transport)
    policy = types.ModuleType("aerospike_sdk.policy")
    policy.Settings, policy.Mode, policy.OpKind, policy.OpShape = Settings, Mode, Kind, Shape
    policy.Behavior = Behavior
    monkeypatch.setitem(sys.modules, policy.__name__, policy)
    monkeypatch.setattr(module.metadata, "distribution", lambda name: types.SimpleNamespace(
        requires=["aerospike-async @ git+https://approved"],
        version="0.9.0a5" if name == "aerospike-sdk" else "0.6.0a6+gptcache.enumfix1",
        files=[__file__], locate_file=lambda path: path, read_text=lambda name: None))
    monkeypatch.setattr(module.metadata, "version", lambda _: "0.6.0a6+gptcache.enumfix1")


@pytest.fixture
def model(monkeypatch, sdk):
    module = importlib.import_module("gptcache.manager.scalar_data.aerospike_storage")
    session = sdk.cluster.create_session.return_value
    storage = select(sdk, behavior=Behavior.DEFAULT)
    storage._configure()
    storage._boot = "00000000-0000-4000-8000-000000000001"
    storage._active = True
    yield storage, session, module
    storage.close()
    assert not session.results, "Unused queued SDK outcomes"


def bins_for(storage, kind, identity=1, **changes):
    bins = dict(fmt=1, scope=storage.cache_scope)
    if kind == "q":
        bins.update(qid=identity, state=0, afmt=1, adm=0, create_on="2026-11-06T01:02:03.000004",
                    last_access="2026-11-06T02:03:04.000005",
                    payload=b'{"v":1,"question":"q","answers":[[0,["s","a"]]],"deps":[],"embedding":null}')
    elif kind == "s":
        bins.update(sid=identity, qid=1, sname="chat", squestion="original")
    elif kind == "root":
        bins.update(boot=storage._boot, bind="a" * 64, phase=1)
    else:
        bins.update(boot=storage._boot, hi=0)
    bins.update(changes)
    return bins


def record_row(storage, kind, identity=None, **changes):
    return Row(storage._key(kind, identity), Record(bins_for(storage, kind, identity, **changes)))


def slots_row(storage, kind, identity, *slots):
    return Row(storage._key(kind, identity), Record({}, slots=slots))


def queue(session, *rows):
    session.results.extend([row] if isinstance(row, Row) else row for row in rows)


class TestLazyActivation:
    @pytest.mark.parametrize("kind,fault", [("root", "missing"), ("sid", "corrupt")])
    def test_fresh_selection_refuses_incomplete_history_without_writes(self, model, kind, fault):
        storage, session, module = model
        for prior in ["root", "qid", "sid", "rid"][:["root", "qid", "sid", "rid"].index(kind)]:
            queue(session, record_row(storage, prior))
        if fault == "missing":
            queue(session, Row(storage._key(kind), result_code=2, exception=NotFound(2)))
        else:
            queue(session, record_row(storage, kind, fmt=2))
        storage._boot = None
        storage._active = False
        with pytest.raises((ValueError, module.AerospikeStorageError)):
            storage.get_ids()
        assert not storage._active
        assert all(not any(name in ("insert", "update", "put", "add", "delete_record")
                           for name, _ in builder.calls) for builder in session.executed)


class TestModelContract:
    @pytest.mark.parametrize("override", [None, "0", "50"])
    def test_shared_namespace_requires_each_owned_set_to_disable_touching(self, model, override):
        storage, session, module = model
        command = "get-config:context=namespace;id=explicit-ns"
        session.configuration.values[command]["n"][command] = (
            "default-read-touch-ttl-pct=50;strong-consistency=true")
        command = "sets/explicit-ns"
        session.configuration.values[command]["n"][command] = ";".join(
            "ns=explicit-ns:set=" + name + ":default-read-touch-ttl-pct=" + value
            for name, value in (("gptc_q", "-1"), ("gptc_s", "-1"), ("gptc_r", "-1"),
                                ("gptc_meta", "-1"), ("gptc_v", override))
            if value is not None)
        with pytest.raises(module.AerospikeStorageError, match="read touching"):
            storage._configuration()
        assert not session.executed

    def test_ready_revalidates_policy_changes_before_record_io(self, model):
        storage, session, module = model
        original = storage._caller.get_settings
        storage._caller.get_settings = lambda *args: replace(original(*args), total_timeout=None)
        with pytest.raises(module.AerospikeStorageError, match="deadline"):
            storage.get_ids()
        assert not session.executed

    def test_batch_order_reservation_and_full_input_prevalidation(self, model):
        storage, session, module = model
        data = module.CacheData("q", "a", create_on=object(), last_access=object())
        queue(session, slots_row(storage, "qid", None, None, 8),
              [Row(storage._key("q", 7), index=0), Row(storage._key("q", 8), index=1)])
        assert storage.batch_insert([data, data]) == [7, 8]
        allocator = session.executed[0]
        assert ("add", ("hi", 2)) in allocator.calls
        assert ("get", ("hi",)) in allocator.calls
        for builder in session.executed:
            names = [name for name, _ in builder.calls]
            assert "never_expire" in names and "with_txn" in names
            assert "include_missing_keys" in names and "fail_on_filtered_out" in names
        payload = dict(session.executed[1].calls)["put"][0]
        assert payload["afmt"] == 1 and payload["adm"] == 0
        assert len(payload["create_on"]) == 26
        before = len(session.executed)
        with pytest.raises(ValueError):
            storage.batch_insert([data, module.CacheData("bad", module.Answer(object()))])
        assert len(session.executed) == before
        assert storage.batch_insert([]) == []

    @pytest.mark.parametrize("value", [0, np.int64(-1)])
    def test_nonpositive_neighbor_ids_are_misses_but_not_valid_mutations(self, model, value):
        storage, session, _ = model
        assert storage.get_data_by_id(value) is None
        with pytest.raises(ValueError):
            storage.mark_deleted([value])
        assert not session.executed

    @pytest.mark.parametrize("boundary", ["entry", "child", "release"])
    def test_session_unknown_never_replays_or_compensates(self, model, boundary):
        storage, session, module = model
        queue(session, slots_row(storage, "sid", None, None, 5))
        if boundary != "entry":
            queue(session, slots_row(storage, "q", 1, None, 1))
        if boundary == "release":
            queue(session, Row(storage._key("s", 5)))
        session.results.append(TimeoutError("lost reply"))
        with pytest.raises(module.AerospikeStorageError) as caught:
            storage.add_session(1, "chat", "q")
        assert caught.value.phase == "UNKNOWN_" + boundary.upper()
        assert caught.value.identity == (1, 5)
        assert len(session.executed) == {"entry": 2, "child": 3, "release": 4}[boundary]

    def test_pending_admission_purge_fails_closed_without_child_query(self, model):
        storage, session, module = model
        queue(session, [record_row(storage, "q", 1, state=-1)],
              record_row(storage, "q", 1, state=-1, adm=1))
        with pytest.raises(module.AerospikeStorageError) as caught:
            storage.clear_deleted_data()
        assert "recovery required" in str(caught.value.outcomes[1])
        assert len(session.executed) == 2

    def test_stream_fully_drained_after_error_and_terminal_error_exposed(self, model):
        storage, session, module = model
        visited = []
        def delivery():
            yield Row(storage._key("q", 1), exception=TimeoutError("transport"))
            visited.append("drained")
            yield record_row(storage, "q", 2)
            raise TimeoutError("terminal")
        session.results.append(delivery())
        with pytest.raises(module.AerospikeStorageError) as caught:
            storage.get_ids()
        assert visited == ["drained"]
        assert len(caught.value.outcomes) == 2

    def test_batch_terminal_stream_preserves_known_prefix(self, model):
        storage, session, module = model
        queue(session, slots_row(storage, "qid", None, None, 2))
        def delivery():
            yield Row(storage._key("q", 1), index=0)
            raise TimeoutError("terminal")
        session.results.append(delivery())
        with pytest.raises(module.AerospikeStorageError) as caught:
            storage.batch_insert([module.CacheData("one", "a"), module.CacheData("two", "b")])
        assert caught.value.outcomes[0]["payload"] == "ACKNOWLEDGED"
        assert caught.value.outcomes[1]["payload"] == "UNKNOWN"

class TestCodec:
    def test_executable_formats_rejected_and_code_looking_data_inert(self, monkeypatch):
        import pickle
        import marshal
        from gptcache.manager.scalar_data import aerospike_storage as module

        def forbidden(*args, **kwargs):
            raise AssertionError("executable deserialization")

        monkeypatch.setattr(pickle, "loads", forbidden)
        monkeypatch.setattr(marshal, "loads", forbidden)
        monkeypatch.setattr(np, "load", forbidden)
        # Protocol-0 GLOBAL/REDUCE is deliberately NOT sent to pickle.loads.
        attack = b"cos\nsystem\n(S'echo unsafe'\ntR."
        with pytest.raises(ValueError):
            module._decode_data(attack)
        text = "__import__('os').system('echo unsafe')"
        payload, _ = module._encode_data(module.CacheData(text, [attack, {"code": text}]))
        question, answers, embedding = module._decode_data(payload)
        assert question == text
        assert [answer.answer for answer in answers] == [attack, {"code": text}]
        assert embedding is None

    @pytest.mark.parametrize("embedding", [None, np.array([], dtype=np.float64),
                                           np.array([1.25, -2, float("nan")])[::-1]])
    def test_ordered_dtos_and_float32_none_vs_empty(self, embedding):
        from gptcache.manager.scalar_data import aerospike_storage as module
        data = module.CacheData(module.Question("q", [module.QuestionDep("second", "d\u00e9", -1),
                                                    module.QuestionDep("first", "", 2)]),
                                [module.Answer(["one", None], 2), module.Answer(b"", 1)], embedding)
        payload, _ = module._encode_data(data)
        question, answers, actual = module._decode_data(payload)
        assert question == data.question
        assert answers == data.answers
        if embedding is None:
            assert actual is None
        else:
            assert actual.dtype == np.dtype("<f4")
            np.testing.assert_array_equal(actual, embedding.astype("<f4"))

class TestScalarContract:
    """Additional public contract gaps; reuse model, not inherited test methods."""

    def test_batch_reordered_acknowledgements_return_input_order_and_naive_now(self, model):
        from datetime import datetime
        storage, session, module = model
        before = datetime.now()
        queue(session, slots_row(storage, "qid", None, None, 42),
              [Row(storage._key("q", 42), index=1), Row(storage._key("q", 41), index=0)])
        assert storage.batch_insert([
            module.CacheData("first", [], create_on=object(), last_access=object()),
            module.CacheData("second", []),
        ]) == [41, 42]
        after = datetime.now()
        puts = [args[0] for name, args in session.executed[-1].calls if name == "put"]
        assert [json.loads(b["payload"])["question"] for b in puts] == ["first", "second"]
        for bins in puts:
            for name in ("create_on", "last_access"):
                value = module._time(bins[name])
                assert value.tzinfo is None and before <= value <= after


class TestFailureBoundaries:
    @pytest.mark.parametrize("change", [{"qid": 2}, {"payload": b"not-json"}])
    def test_acknowledged_touch_corruption_never_returns_dto_or_replays(self, model, change):
        storage, session, module = model
        bins = bins_for(storage, "q", 1, **change)
        slots = [bins[name] for name in module._BINS["q"][:7]]
        queue(session, slots_row(storage, "q", 1, *slots))
        with pytest.raises((ValueError, module.AerospikeStorageError)):
            storage.get_data_by_id(1)
        assert len(session.executed) == 1  # no session fetch, diagnostic or retry

    def test_partial_purge_reports_each_parent_and_never_deletes_failed_parent(self, model):
        storage, session, module = model
        queue(session, [record_row(storage, "q", 1, state=-1),
                        record_row(storage, "q", 2, state=-1)],
              record_row(storage, "q", 1, state=-1), [], [],
              Row(storage._key("q", 1)),
              record_row(storage, "q", 2, state=-1, adm=1))
        with pytest.raises(module.AerospikeStorageError) as caught:
            storage.clear_deleted_data()
        assert caught.value.outcomes[1] == "PURGED_OR_ABSENT"
        assert "recovery required" in str(caught.value.outcomes[2])
        deletes = [dict(b.calls)["update"][0] for b in session.executed
                   if any(n == "delete_record" for n, _ in b.calls)]
        assert deletes == [storage._key("q", 1)]


class TestOperatorPrimitiveBoundary:
    @staticmethod
    def validator(monkeypatch, callback):
        runtime = types.ModuleType("gptcache.manager.scalar_data._aerospike_operator_runtime")
        runtime._validate_provider_context = callback
        monkeypatch.setitem(sys.modules, runtime.__name__, runtime)

    @pytest.mark.parametrize("root_attempted", [False, True])
    def test_initialization_refuses_existing_scoped_vectors_before_any_write(
            self, model, monkeypatch, root_attempted):
        storage, session, module = model
        actions = []
        self.validator(monkeypatch, lambda context, **binding: actions.append(binding["action"]))
        root = (record_row(storage, "root", phase=0) if root_attempted
                else Row(storage._key("root"), result_code=Code.KEY_NOT_FOUND_ERROR))
        item = DataSet.of(storage.namespace, "gptc_v").id(
            module._json(["gptc", 1, storage.cache_scope, "v", 1]))
        queue(session, root, [], [], [], Row(item, Record({"scope": storage.cache_scope})))
        with pytest.raises(module.AerospikeStorageError, match="existing vectors"):
            storage._initialize_scope(initialization_context=object(), boot=storage._boot,
                                      binding="a" * 64, root_attempted=root_attempted)
        assert not storage._active
        assert actions == ["initialize"]
        assert [builder.target.set_name for builder in session.executed] == [
            "gptc_meta", "gptc_q", "gptc_s", "gptc_r", "gptc_v",
        ]
        assert ("where", (storage._eq("scope", storage.cache_scope),)) in session.executed[-1].calls
        assert not any(name == "insert" for b in session.executed for name, _ in b.calls)
