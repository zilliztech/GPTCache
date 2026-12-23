from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from enum import Enum
from importlib import metadata
from threading import Event
from unittest.mock import Mock

import pytest

from test_aerospike_storage import Code, Row, SDKError, queue, record_row, slots_row
from test_aerospike_storage import model as model, no_network_or_installs as no_network_or_installs, sdk as sdk


@pytest.fixture
def transactional(model):
    storage, session, module = model
    storage._sc = True
    events = []
    session.abort = Mock(return_value=storage._transport.AbortStatus.OK)
    session.commit = Mock(return_value=storage._transport.CommitStatus.OK)

    @contextmanager
    def transaction():
        events.append("begin")
        try:
            yield session
        except BaseException:
            events.append("abort")
            raise
        else:
            events.append("commit")

    session.transaction = Mock(side_effect=transaction)
    return storage, session, module, events


def test_sc_batch_is_one_transaction_including_initial_session(transactional):
    storage, session, module, events = transactional
    queue(session, slots_row(storage, "qid", None, None, 1),
          Row(storage._key("q", 1)),
          slots_row(storage, "sid", None, None, 1),
          Row(storage._key("q", 1)), Row(storage._key("s", 1)))
    assert storage.batch_insert([module.CacheData("q", "a", session_id="chat")]) == [1]
    assert events == ["begin", "commit"]
    assert all(name != "with_txn" for b in session.executed for name, _ in b.calls)
    assert not any(name == "add" and args[0] == "adm"
                   for b in session.executed for name, args in b.calls)


def test_sc_batch_aborts_on_later_record_failure(transactional):
    storage, session, module, events = transactional
    queue(session, slots_row(storage, "qid", None, None, 2),
          [Row(storage._key("q", 1), index=0),
           Row(storage._key("q", 2), index=1, result_code=Code.RECORD_TOO_BIG)])
    with pytest.raises(module.AerospikeStorageError):
        storage.batch_insert([module.CacheData("q", "a"), module.CacheData("q2", "a2")])
    assert events == ["begin", "abort"]


def test_sc_batch_conflict_after_acknowledgment_retries_all_inputs(transactional, monkeypatch):
    storage, session, module, events = transactional
    monkeypatch.setattr(module.time, "sleep", Mock())
    queue(session, slots_row(storage, "qid", None, None, 2),
          [Row(storage._key("q", 1), index=0),
           Row(storage._key("q", 2), index=1, result_code=Code.MRT_BLOCKED)],
          slots_row(storage, "qid", None, None, 2),
          [Row(storage._key("q", 1), index=0), Row(storage._key("q", 2), index=1)])
    assert storage.batch_insert(all_data=iter([
        module.CacheData("q", "a"), module.CacheData("q2", "a2")])) == [1, 2]
    assert events == ["begin", "abort", "begin", "commit"]


def test_sc_conflict_retry_is_bounded(transactional, monkeypatch):
    storage, session, module, events = transactional
    monkeypatch.setattr(module.time, "sleep", Mock())
    for _ in range(32):
        queue(session, Row(storage._key("qid"), result_code=Code.MRT_BLOCKED))
    with pytest.raises(module.AerospikeStorageError) as error:
        storage.batch_insert([module.CacheData("q", "a")])
    assert error.value.phase == "ABORTED_TRANSACTION"
    assert error.value.retryable
    assert events == ["begin", "abort"] * 32


def test_sc_query_in_transaction_rereads_enumerated_keys(transactional):
    storage, session, _, events = transactional
    queue(session, [record_row(storage, "s", 1)],
          Row(storage._key("s", 1), result_code=Code.KEY_NOT_FOUND_ERROR))
    with storage._transaction():
        assert storage.list_sessions(key=1) == []
    assert events == ["begin", "commit"]
    assert len(session.executed) == 2


@pytest.mark.parametrize("missing", ["root", "sid"])
def test_sc_existing_history_is_never_backfilled(transactional, missing):
    storage, session, module, events = transactional
    command = "get-config:context=namespace;id=explicit-ns"
    session.configuration.values[command]["n"][command] = (
        "default-read-touch-ttl-pct=0;strong-consistency=true")
    if missing == "root":
        queue(session, Row(storage._key("root"), result_code=Code.KEY_NOT_FOUND_ERROR))
    else:
        queue(session, record_row(storage, "root"))
        for kind in ("qid", "sid", "rid"):
            if kind == missing:
                queue(session, Row(storage._key(kind), result_code=Code.KEY_NOT_FOUND_ERROR))
                break
            queue(session, record_row(storage, kind))
    with pytest.raises(module.AerospikeStorageError):
        storage.create()
    assert events == ["begin", "abort"]
    assert not storage._active
    assert all(name not in ("put", "add", "delete_record")
               for builder in session.executed for name, _ in builder.calls)


@pytest.mark.parametrize("outcome", ["commit", "abort"])
def test_shared_provider_ready_waits_for_scope_transaction_to_settle(transactional, outcome):
    storage, session, module, events = transactional
    storage._active = False
    original_boot = storage._boot
    boot = "00000000-0000-4000-8000-000000000002"
    entered, release, checking, checked = Event(), Event(), Event(), Event()
    finalizer = getattr(session, outcome)
    status = finalizer.return_value

    def settle():
        entered.set()
        assert release.wait(5)
        return status

    finalizer.side_effect = settle

    def activate():
        storage._boot, storage._active = boot, True
        if outcome == "abort":
            raise module.AerospikeStorageError("abort scope activation")

    def check_ready():
        checking.set()
        try:
            storage._ready()
            return storage._boot, storage._active
        finally:
            assert storage._transaction_session.get() is None
            checked.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(storage._run_atomic, activate)
        try:
            assert entered.wait(5)
            second = executor.submit(check_ready)
            assert checking.wait(5)
            assert not checked.wait(0.1)
        finally:
            release.set()
        if outcome == "commit":
            first.result(timeout=5)
            assert second.result(timeout=5) == (boot, True)
        else:
            with pytest.raises(module.AerospikeStorageError) as error:
                first.result(timeout=5)
            assert error.value.phase == "ABORTED_TRANSACTION"
            with pytest.raises(module.AerospikeStorageError, match="validated ACTIVE metadata"):
                second.result(timeout=5)
            assert (storage._boot, storage._active) == (original_boot, False)
    assert events == ["begin", outcome]
    assert storage._transaction_session.get() is None


@pytest.fixture(params=["offline", "released"])
def public_transactional(request, monkeypatch):
    if request.param == "released":
        try:
            sdk_version = metadata.version("aerospike-sdk")
        except metadata.PackageNotFoundError:
            pytest.skip("Optional Aerospike SDK wheel is not installed")
        if sdk_version not in ("1.0.0", "1.1.0"):
            pytest.skip("Requires a supported public Aerospike SDK release")
        # Import the wheel enum before the transactional fixture installs its SDK doubles.
        from aerospike_sdk import TxnStatus
    else:
        TxnStatus = Enum("TxnStatus", {
            name: name.lower() for name in (
                "COMMITTED", "ALREADY_COMMITTED", "ROLL_FORWARD_CLOSE_ABANDONED",
                "ABORTED", "ALREADY_ABORTED", "ROLL_BACK_CLOSE_ABANDONED", "ROLL_BACK_ABANDONED",
            )
        })

    storage, session, module, events = request.getfixturevalue("transactional")
    monkeypatch.setattr(storage._sdk, "TxnStatus", TxnStatus, raising=False)
    session.commit.return_value = TxnStatus.COMMITTED
    session.abort.return_value = TxnStatus.ABORTED
    return storage, session, module, events, TxnStatus


@pytest.mark.parametrize("status_name", [
    "COMMITTED", "ALREADY_COMMITTED", "ROLL_FORWARD_CLOSE_ABANDONED",
])
def test_sc_public_commit_confirms_rolled_forward_writes(public_transactional, status_name):
    storage, session, _, events, statuses = public_transactional
    session.commit.return_value = getattr(statuses, status_name)
    operation = Mock(return_value="result")
    assert storage._run_atomic(operation) == "result"
    assert events == ["begin", "commit"]
    operation.assert_called_once_with()
    session.commit.assert_called_once_with()
    session.abort.assert_not_called()
    assert storage._transaction_session.get() is None


@pytest.mark.parametrize("status_name", [
    "ABORTED", "ALREADY_ABORTED", "ROLL_BACK_CLOSE_ABANDONED",
])
def test_sc_public_abort_allows_conflict_retry_after_rollback(public_transactional, monkeypatch, status_name):
    storage, session, module, events, statuses = public_transactional
    monkeypatch.setattr(module.time, "sleep", Mock())
    session.abort.return_value = getattr(statuses, status_name)
    operation = Mock(side_effect=[SDKError(Code.MRT_BLOCKED), "result"])
    assert storage._run_atomic(operation) == "result"
    assert events == ["begin", "abort", "begin", "commit"]
    assert operation.call_count == 2
    session.abort.assert_called_once_with()
    assert storage._transaction_session.get() is None


@pytest.mark.parametrize("finalizer, status", [
    ("commit", "ABORTED"), ("commit", None),
    ("abort", "ROLL_BACK_ABANDONED"), ("abort", None),
])
def test_sc_public_unconfirmed_finalization_is_never_replayed(public_transactional, finalizer, status):
    storage, session, module, _, statuses = public_transactional
    failure = SDKError(Code.MRT_BLOCKED) if finalizer == "abort" else None
    operation = Mock(side_effect=failure)
    finalize = getattr(session, finalizer)
    cause = None
    if status is None:
        cause = RuntimeError("finalization failed")
        finalize.side_effect = cause
    else:
        finalize.return_value = getattr(statuses, status)
    with pytest.raises(module.AerospikeStorageError) as error:
        storage._run_atomic(operation)
    assert error.value.phase == "UNKNOWN_TRANSACTION"
    assert not error.value.retryable
    if cause is not None:
        assert error.value.__cause__ is cause
    else:
        assert str(error.value.__cause__) == "Transaction {} was not confirmed".format(finalizer)
    operation.assert_called_once_with()
    session.transaction.assert_called_once_with()
    finalize.assert_called_once_with()
    assert storage._transaction_session.get() is None
