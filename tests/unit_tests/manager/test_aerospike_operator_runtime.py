"""Real seal, journal, flock and pipe tests with explicit OS/SDK boundaries.

No Docker or network is used. Container mount/process/network observations are
boundary fixtures, not evidence that Docker propagated EOF or isolated a server.
"""

from copy import deepcopy
import hashlib
from importlib import metadata
import json
import os
import sys
from types import SimpleNamespace
import uuid

import pytest

if sys.platform != "linux":
    pytest.skip("The Aerospike AP operator uses Linux process and filesystem APIs", allow_module_level=True)

from gptcache.manager.scalar_data import aerospike_operator as op
from gptcache.manager.scalar_data import _aerospike_operator_runtime as rt


def test_runtime_diagnostic_never_serializes_exception_values(capsys):
    secret = "credential-password-payload-TOPSECRET"
    try:
        raise ValueError(secret)
    except ValueError as exc:
        rt._diagnostic(exc)
    captured = capsys.readouterr()
    assert secret not in captured.err
    assert json.loads(captured.err) == {
        "diagnostic": "RUNTIME_REFUSED", "type": "ValueError", "frames": []}


def test_released_sdk_resolves_and_passes_offline_smoke():
    try:
        sdk_version = metadata.version("aerospike-sdk")
    except metadata.PackageNotFoundError:
        pytest.skip("Optional aerospike-sdk is not installed")
    if sdk_version != "1.1.0":
        pytest.skip("This smoke test targets released aerospike-sdk 1.1.0")
    dependencies = rt._dependencies()
    pair = rt._bundle_sdk_pair({name: dist.version for name, dist in dependencies.items()})
    assert pair == ("1.1.0", "aerospike-native", "1.1.0")
    rt._verify_relocated_sdk(sys.prefix, *pair)
    for mismatched_pair in ((pair[0], pair[1], "1.0.0"), ("1.0.0", pair[1], pair[2])):
        with pytest.raises(op.OperatorRefusal, match="BUNDLE_RELOCATION_SDK_PAIR_MISMATCH"):
            rt._verify_relocated_sdk(sys.prefix, *mismatched_pair)


BOOT = str(uuid.UUID(int=1))
MANIFEST = "a" * 64
PUBLIC, MAINTENANCE = "b" * 64, "c" * 64
START = "2026-01-01T00:00:03.000000000Z"
INTENT = {"namespace": "test", "cache_scope": "owned", "intent_id": "new",
          "vector_binding": "new-vector", "boot": BOOT, "root_attempted": True,
          "status": "INITIALIZING"}
INTENT["binding"] = hashlib.sha256(op._json({
    k: INTENT[k] for k in ("namespace", "cache_scope", "intent_id", "vector_binding")
})).hexdigest()


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    journal = tmp_path / "journal"
    journal.mkdir(mode=0o700)
    journal.chmod(0o700)
    op._Journal.enroll(str(journal), MANIFEST)
    root, data, proc, net = [tmp_path / name for name in ("runtime", "data", "proc", "net")]
    for p in (root, data, proc, net):
        p.mkdir(mode=0o755)
        p.chmod(0o755)
    (root / "source.py").write_text("fixed framework fixture\n")
    (root / "source.py").chmod(0o444)
    (data / "operator.dat").write_bytes(b"persistent-file")
    (data / "operator.dat").chmod(0o644)
    (proc / "1").mkdir()
    (net / "lo").mkdir()
    config = tmp_path / "aerospike.conf"
    config.write_bytes(b"fixed reviewed config\n")
    config.chmod(0o444)
    for name, value in (("_ROOT", root), ("_JOURNAL", journal), ("_DATA", data),
                        ("_CONFIG", config), ("_PROC", proc), ("_NET", net)):
        monkeypatch.setattr(rt, name, str(value))
    payload = op._tree_digest(str(root))
    deployment = {
        "namespace": "test", "runtime_sha256": payload,
        "containers": {"public": PUBLIC, "maintenance": MAINTENANCE},
        "data": {"device": data.stat().st_dev, "inode": data.stat().st_ino},
        "configs": {mode: {"device": config.stat().st_dev, "inode": config.stat().st_ino,
                           "sha256": rt._sha(config)} for mode in ("public", "maintenance")}}
    server = {"pid": 4321, "ticks": 12345, "state": "S", "argv_sha256": "d" * 64}
    incarnation = {"mode": "maintenance", "container": MAINTENANCE, "started": START,
                   "pid": 4321, "identity": "e" * 64, "processes": [server]}
    monkeypatch.setattr(op, "_process", lambda pid: deepcopy(server) if pid == 1 else None)
    monkeypatch.setattr(rt.socket, "gethostname", lambda: MAINTENANCE[:12])
    mounts = {str(p): {"ro"} for p in (root, journal, config)}
    mounts[str(data)] = {"rw"}
    monkeypatch.setattr(rt, "_mounts", lambda: deepcopy(mounts))
    stopped = {"started": "2026-01-01T00:00:01.000000000Z",
               "finished": "2026-01-01T00:00:02.000000000Z",
               "identity": "f" * 64, "log_sha256": "0" * 64,
               "clean_times_ns": [op._timestamp_ns("2026-01-01T00:00:02.000000000Z")]}
    holder = op._Journal(str(journal), MANIFEST)
    state = holder.state
    state["stop_proofs"] = {PUBLIC: stopped}
    holder.store(state)
    controller = {"pid": os.getpid(), "ticks": 999, "state": "S", "argv_sha256": "1" * 64}
    request = {"version": 1, "operation": "initialize", "attempt": "2" * 32,
               "nonce": "3" * 32, "namespace": "test", "intent": deepcopy(INTENT),
               "qids": [], "historical_root_attempted": False, "proof": {}}
    control = {"nonce": request["nonce"], "incarnation": incarnation,
               "data_file": op._identity((data / "operator.dat").stat()) +
               [(data / "operator.dat").stat().st_size], "deployment": deployment,
               "intents": {"new": deepcopy(INTENT)},
               "pending": {"attempt": request["attempt"], "operation": "initialize",
                           "intent_id": "new", "qids": [], "outcome": "UNKNOWN",
                           "historical_root_attempted": False,
                           "controller_process": controller, "host_boot": op._host_boot()}}
    holder._control(control)
    state = holder.state
    request["proof"] = {k: state[k] for k in (
        "manifest", "sequence", "directory", "lock", "stop_proofs")}
    request["proof"].update(controller_pid=os.getpid(), host_boot=op._host_boot(),
                            controller_process=controller, deployment=deployment,
                            incarnation=incarnation, data_file=control["data_file"],
                            payload=payload)
    read, write = os.pipe()
    result = SimpleNamespace(request=request, read=read, write=write, holder=holder,
                             control=control, root=root, data=data, config=config,
                             proc=proc, net=net, mounts=mounts, journal=journal)
    yield result
    rt._CONTEXTS.clear()
    monkeypatch.setattr(rt, "_OWNED_PROVIDER", None)
    holder.close()
    os.close(read)
    if result.write is not None:
        os.close(result.write)


def provider():
    return SimpleNamespace(namespace="test", cache_scope="owned", _closed=False,
                           _session=object(), _cluster=object(), _boot=None)


def mint(boundary, monkeypatch):
    lease = rt._Lease(boundary.request, boundary.read)
    p = provider()
    monkeypatch.setattr(rt, "_OWNED_PROVIDER", p)
    return lease, p, rt._mint(p, lease)


def validate(context, p, action="initialize", **kwargs):
    values = dict(provider=p, action=action, namespace="test", cache_scope="owned",
                  qids=(), boot=BOOT, binding=INTENT["binding"])
    values.update(kwargs)
    rt._validate_provider_context(context, **values)


def test_real_context_and_current_one_shot_attempt(boundary, monkeypatch):
    lease, p, context = mint(boundary, monkeypatch)
    try:
        assert validate(context, p) is None
        assert validate(context, p, "create_root") is None
        validate(context, p, "activate")
        with pytest.raises(op.OperatorRefusal, match="ROOT_ATTEMPT"):
            validate(context, p, "create_root")
    finally:
        lease.close()
    with pytest.raises(op.OperatorRefusal, match="LEASE_EXPIRED"):
        validate(context, p)


def test_no_deserialized_context_authority():
    with pytest.raises(op.OperatorRefusal, match="INVALID_PROVIDER_CONTEXT"):
        validate({"verified": True}, provider())
    with pytest.raises(TypeError):
        rt.DockerMaintenanceContext()


@pytest.mark.parametrize("fault", ["network", "mount", "process", "settlement"])
def test_actual_os_guard_with_boundary_observations(boundary, monkeypatch, fault):
    lease, p, context = mint(boundary, monkeypatch)
    try:
        if fault == "network":
            (boundary.net / "eth0").mkdir()
        elif fault == "mount":
            boundary.mounts[str(boundary.root)] = {"rw"}
        elif fault == "process":
            (boundary.proc / "999").mkdir()
            monkeypatch.setattr(op, "_process", lambda pid: {
                "pid": pid, "ticks": 1, "state": "S", "argv_sha256": "0" * 64})
        else:
            lease.request["proof"]["stop_proofs"] = {}
        with pytest.raises((op.OperatorRefusal, OSError)):
            validate(context, p)
        assert lease.closed
    finally:
        lease.close()


@pytest.mark.parametrize("fault", ["source", "symlink"])
def test_payload_checkpoint_refuses_drift(boundary, fault):
    lease = rt._Lease(boundary.request, boundary.read)
    try:
        source = boundary.root / "source.py"
        if fault == "source":
            source.chmod(0o644)
            source.write_text("changed")
        else:
            (boundary.root / "link").symlink_to(source)
        with pytest.raises(op.OperatorRefusal):
            lease.check(verify_payload=True)
        assert lease.closed
    finally:
        lease.close()
    with pytest.raises(op.OperatorRefusal):
        rt._Lease(boundary.request, boundary.read)


def persist(boundary):
    request = boundary.request
    control = deepcopy(boundary.control)
    control["deployment"] = request["proof"]["deployment"]
    control["incarnation"] = request["proof"]["incarnation"]
    control["intents"] = {request["intent"]["intent_id"]: deepcopy(request["intent"])}
    control["pending"].update(operation=request["operation"], qids=request["qids"],
                              historical_root_attempted=request["historical_root_attempted"])
    boundary.holder._control(control)
    boundary.control = control
    request["proof"]["sequence"] = boundary.holder.state["sequence"]


def test_recovery_cannot_reuse_initial_unknown_boot(boundary, monkeypatch):
    boundary.request.update(operation="recover", qids=[7])
    boundary.request["intent"]["status"] = "ACTIVE"
    persist(boundary)
    lease, p, context = mint(boundary, monkeypatch)
    try:
        validate(context, p, "recover", qids=(7,), boot=None, binding=None)
        with pytest.raises(op.OperatorRefusal, match="BOOT_NOT_REVALIDATED"):
            validate(context, p, "recover", qids=(7,), boot=None, binding=None)
    finally:
        lease.close()


@pytest.mark.parametrize("data", [b"", b"{}", b'{"v":1,"v":2}\n'])
def test_invalid_or_eof_input_never_dispatches(data):
    read, write = os.pipe()
    os.write(write, data)
    os.close(write)
    try:
        with pytest.raises(op.OperatorRefusal):
            rt._read_request(read)
    finally:
        os.close(read)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Optional SDK runtime requires Python >=3.11")
def test_runtime_redacts_all_exception_payloads_and_closes_owned_session(boundary, monkeypatch):
    p = provider()
    closed = []
    p.close = lambda: closed.append(True)
    p._initialize_scope = lambda **kw: (_ for _ in ()).throw(
        RuntimeError("password://credential-private-payload"))
    monkeypatch.setattr(rt, "_provider", lambda lease: p)
    result = rt._dispatch(boundary.request, boundary.read)
    assert result["status"] == "REFUSED"
    assert b"credential" not in op._json(result)
    assert closed == [True]
    assert rt._CONTEXTS == {}


@pytest.mark.parametrize("operation", ["validate", "initialize", "recover"])
def test_public_incarnation_readonly_only(boundary, monkeypatch, operation):
    request = boundary.request
    request["operation"] = operation
    request["intent"]["status"] = "ACTIVE"
    incarnation = request["proof"]["incarnation"]
    incarnation.update(mode="public", container=PUBLIC)
    monkeypatch.setattr(rt.socket, "gethostname", lambda: PUBLIC[:12])
    state = boundary.holder.state
    state["stop_proofs"][MAINTENANCE] = deepcopy(state["stop_proofs"][PUBLIC])
    boundary.holder.store(state)
    request["proof"]["stop_proofs"] = boundary.holder.state["stop_proofs"]
    persist(boundary)
    if operation == "validate":
        lease = rt._Lease(request, boundary.read)
        lease.check()
        lease.close()
    else:
        with pytest.raises(op.OperatorRefusal, match="MODE_NOT_AUTHORIZED"):
            rt._Lease(request, boundary.read)
