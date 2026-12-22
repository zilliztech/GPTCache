"""Production stop/journal primitives; only Docker and /proc are boundary fakes."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

if sys.platform != "linux":
    pytest.skip("The Aerospike AP operator uses Linux process and filesystem APIs", allow_module_level=True)

from gptcache.manager.scalar_data import aerospike_operator as op


CONTAINER = "a" * 64
MANIFEST = "b" * 64
ARGV_HASH = hashlib.sha256(b"/usr/bin/asd\0--foreground\0").hexdigest()
START = "2026-11-06T01:00:00.000000001Z"
FINISH = "2026-11-06T01:00:01.000000002Z"


@pytest.fixture
def directory(tmp_path):
    path = tmp_path / "journal"
    path.mkdir(mode=0o700)
    op._Journal.enroll(path, MANIFEST)
    return path


def read(path):
    return json.loads((path / "receipt.json").read_bytes())


def test_failed_reenrollment_preserves_existing_journal(directory):
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    identities = {p.name: op._identity(p.stat()) for p in directory.iterdir()}
    with pytest.raises(op.OperatorRefusal, match="JOURNAL_NOT_EMPTY"):
        op._Journal.enroll(directory, MANIFEST)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    assert {p.name: op._identity(p.stat()) for p in directory.iterdir()} == identities


class DockerBoundary:
    def __init__(self, directory):
        self.directory = directory
        self.calls = []
        self.processes = {
            456: {"pid": 456, "ticks": 123, "state": "S", "argv_sha256": ARGV_HASH}}
        self.row = {
            "Id": CONTAINER, "Image": "sha256:" + "c" * 64,
            "HostConfig": {
                "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
                "Privileged": False, "PidMode": "", "Devices": [], "CapAdd": None,
                "NetworkMode": "none", "PortBindings": {}},
            "Mounts": [{"Type": "bind", "Source": "/owned/data",
                        "Destination": "/opt/aerospike/data", "RW": True}],
            "Config": {"Entrypoint": ["/usr/bin/asd"], "Cmd": ["--foreground"],
                       "User": ""},
            "State": {"Status": "running", "Running": True, "Restarting": False,
                      "Dead": False, "Paused": False, "Error": "", "OOMKilled": False,
                      "Pid": 456, "ExitCode": 0,
                      "StartedAt": START, "FinishedAt": "0001-01-01T00:00:00Z"}}
        self.identity = op._server_identity(self.row)
        self.log = FINISH + " INFO finished clean shutdown - exiting\n"
        self.after_stop = None

    def inspect(self, container):
        assert container == CONTAINER
        self.calls.append("inspect")
        return deepcopy(self.row)

    def pids(self, container):
        assert container == CONTAINER
        self.calls.append("top")
        return sorted(self.processes)

    def stop(self, container):
        assert container == CONTAINER
        self.calls.append("stop")
        saved = read(self.directory)
        assert saved["state"] == "MAINTENANCE"
        assert saved["stop_intents"][container]["started"] == START
        assert saved["stop_intents"][container]["old_processes"][0]["ticks"] == 123
        self.row["State"].update(Status="exited", Running=False, Pid=0,
                                 FinishedAt=FINISH)
        self.processes.clear()
        if self.after_stop:
            self.after_stop()

    def logs(self, container, started, finished):
        assert (container, started, finished) == (CONTAINER, START, FINISH)
        self.calls.append("logs")
        return self.log

    def process(self, pid):
        return deepcopy(self.processes.get(pid))


@pytest.fixture
def docker(directory, monkeypatch):
    boundary = DockerBoundary(directory)
    monkeypatch.setattr(op, "_process", boundary.process)
    return boundary


def stop(docker, journal):
    return op._clean_stop(docker, journal, container=CONTAINER,
                          expected_identity=docker.identity,
                          allowed_argv_sha256={ARGV_HASH})


class ControllerCrash(BaseException):
    pass


@pytest.mark.parametrize("field,value", [
    ("ExitCode", 137), ("OOMKilled", True), ("FinishedAt", START),
])
def test_unclean_terminal_refuses(directory, docker, field, value):
    def damage():
        docker.row["State"][field] = value
    docker.after_stop = damage
    with op._Journal(directory, MANIFEST) as journal:
        with pytest.raises(op.OperatorRefusal):
            stop(docker, journal)
    assert read(directory)["stop_proofs"] == {}
    assert read(directory)["state"] == "MAINTENANCE"


def test_store_fsync_order_before_stop(directory, docker, monkeypatch):
    events = []
    fsync, replace, docker_stop = op.os.fsync, op.os.replace, docker.stop
    def sync(fd):
        events.append("directory-sync" if os.path.isdir("/proc/self/fd/" + str(fd))
                      else "file-sync")
        return fsync(fd)
    def rename(*args, **kwargs):
        events.append("replace")
        return replace(*args, **kwargs)
    def stop_after_durable_intent(container):
        assert events == ["file-sync", "replace", "directory-sync"]
        events.append("stop")
        docker_stop(container)
    monkeypatch.setattr(op.os, "fsync", sync)
    monkeypatch.setattr(op.os, "replace", rename)
    monkeypatch.setattr(docker, "stop", stop_after_durable_intent)
    with op._Journal(directory, MANIFEST) as journal:
        proof = stop(docker, journal)
    assert events == ["file-sync", "replace", "directory-sync", "stop",
                      "file-sync", "replace", "directory-sync"]
    assert read(directory)["stop_proofs"][CONTAINER] == proof


MAINTENANCE = "d" * 64
BOOT = "6b3a6d06-6865-49f7-917c-e8ff46ed9d3a"
CONFIG = """service {
    proto-fd-max 1024
}
network {
    service {
        address any
        port 3000
    }
}
namespace test {
    replication-factor 1
    storage-engine device {
        file /opt/aerospike/data/operator.dat
        filesize 1G
    }
}
"""


def resource(path, directory=False):
    info = path.stat()
    value = {"path": str(path), "device": info.st_dev, "inode": info.st_ino}
    if not directory:
        value["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return value


class ControllerDocker:
    """OS/Docker command boundary only; all orchestration above is production."""

    def __init__(self, manifest, journal, runtime):
        self.manifest, self.journal = manifest, journal
        self.calls, self.processes, self.rows = [], {}, {}
        self.clock = 1
        self.next_pid = 456
        self.image_config = {"Entrypoint": ["/entrypoint.sh"], "Cmd": ["asd"],
                             "User": "", "Env": ["PATH=/usr/bin:/bin"], "WorkingDir": ""}
        for mode, container in manifest["containers"].items():
            row = deepcopy(DockerBoundary(journal).row)
            row["Id"], row["Config"] = container, deepcopy(self.image_config)
            row["HostConfig"]["NetworkMode"] = "none" if mode == "maintenance" else "bridge"
            row["HostConfig"]["PortBindings"] = {} if mode == "maintenance" else {
                "3000/tcp": [{"HostIp": "127.0.0.1",
                              "HostPort": str(manifest["public_port"])}]}
            row["NetworkSettings"] = {"Networks": {
                "none" if mode == "maintenance" else "bridge": {}}, "Ports": {}}
            row["Mounts"] = [
                {"Type": "bind", "Source": manifest["data"]["path"],
                 "Destination": "/opt/aerospike/data", "RW": True},
                {"Type": "bind", "Source": manifest["configs"][mode]["path"],
                 "Destination": "/etc/aerospike/aerospike.conf", "RW": False},
                {"Type": "bind", "Source": str(runtime), "Destination": "/op", "RW": False},
                {"Type": "bind", "Source": str(journal), "Destination": "/op/journal",
                 "RW": False}]
            row["State"].update(Status="created", Running=False, Pid=0,
                                StartedAt="0001-01-01T00:00:00Z")
            self.rows[container] = row
        self._run_server(manifest["containers"]["public"])

    def _stamp(self):
        self.clock += 1
        return "2026-11-06T01:00:{:02d}.000000001Z".format(self.clock)

    def _run_server(self, container):
        self.next_pid += 1
        self.rows[container]["State"].update(
            Status="running", Running=True, Pid=self.next_pid, StartedAt=self._stamp())
        self.processes[self.next_pid] = {
            "pid": self.next_pid, "ticks": self.next_pid * 10,
            "state": "S", "argv_sha256": ARGV_HASH}

    def daemon(self):
        return "owned-daemon"

    def image(self, image):
        assert image == self.manifest["image"]
        return deepcopy(self.image_config)

    def inspect(self, container):
        self.calls.append(("inspect", container))
        return deepcopy(self.rows[container])

    def pids(self, container):
        main = self.rows[container]["State"]["Pid"]
        return [main] + [pid for pid, row in self.processes.items()
                         if row["argv_sha256"] != ARGV_HASH] if main else []

    def stop(self, container):
        self.calls.append(("stop", container))
        receipt = read(self.journal)
        assert receipt["state"] == "MAINTENANCE"
        assert receipt["stop_intents"][container]["server_pid"] > 0
        main = self.rows[container]["State"]["Pid"]
        self.processes.pop(main)
        self.processes = {pid: row for pid, row in self.processes.items()
                          if row["argv_sha256"] == ARGV_HASH}
        self.rows[container]["State"].update(
            Status="exited", Running=False, Pid=0, FinishedAt=self._stamp())

    def start(self, container):
        self.calls.append(("start", container))
        assert read(self.journal)["state"] == "MAINTENANCE"
        assert not any(row["State"]["Running"] for row in self.rows.values())
        other = next(key for key in self.rows if key != container)
        assert other in read(self.journal)["stop_proofs"]
        self._run_server(container)

    def logs(self, container, started, finished):
        self.calls.append(("logs", container))
        assert self.rows[container]["State"]["StartedAt"] == started
        assert self.rows[container]["State"]["FinishedAt"] == finished
        return finished + " INFO finished clean shutdown - exiting\n"


@pytest.fixture
def controller(tmp_path, monkeypatch):
    journal = tmp_path / "journal"
    journal.mkdir(mode=0o700)
    data = tmp_path / "data"
    data.mkdir(mode=0o755)
    data.chmod(0o755)
    (data / "operator.dat").write_bytes(b"persistent-existing-history")
    (data / "operator.dat").chmod(0o644)
    public, maintenance = tmp_path / "public.conf", tmp_path / "maintenance.conf"
    public.write_text(CONFIG)
    maintenance.write_text(CONFIG.replace("address any", "address 127.0.0.1"))
    public.chmod(0o644)
    maintenance.chmod(0o644)
    runtime = journal / "runtime"
    runtime.mkdir(mode=0o755)
    runtime.chmod(0o755)
    (runtime / "source-shaped-fixture.txt").write_text("No SDK mutation is simulated here.")
    (runtime / "source-shaped-fixture.txt").chmod(0o644)
    manifest = {
        "recipe": "local-precreated-file-v1", "host": MANIFEST, "daemon": "owned-daemon",
        "namespace": "test", "image": "sha256:" + "c" * 64,
        "containers": {"public": CONTAINER, "maintenance": MAINTENANCE},
        "data": resource(data, True),
        "configs": {"public": resource(public), "maintenance": resource(maintenance)},
        "runtime_sha256": op._tree_digest(str(runtime)),
        "server_argv_sha256": [ARGV_HASH], "public_port": 43200,
        "launchers": {"recipe": "trusted-manual-gate-v1", "gate": str(journal),
                      "automatic_restart": False, "queues": "discard-old-admissions",
                      "writer_argv_sha256": [], "writers": []}}
    path = tmp_path / "manifest.json"
    path.write_bytes(op._json(manifest))
    path.chmod(0o600)
    # Provisioning is separate, explicit, and happens before installing the RO bundle.
    runtime.rename(tmp_path / "fixture-runtime")
    op._Journal.enroll(journal, hashlib.sha256(path.read_bytes()).hexdigest())
    (tmp_path / "fixture-runtime").rename(runtime)
    instance = op.DockerMaintenanceOperator.from_manifest(path, journal_dir=journal)
    docker = ControllerDocker(manifest, journal, runtime)
    instance.docker = docker
    monkeypatch.setattr(op, "_host_id", lambda: MANIFEST)
    monkeypatch.setattr(op, "_host_boot", lambda: BOOT)
    monkeypatch.setattr(op, "_host_writers", lambda allowed: {})
    own_process = op._process(os.getpid())
    monkeypatch.setattr(op, "_process", lambda pid: deepcopy(
        own_process if pid == os.getpid() else docker.processes.get(pid)))
    monkeypatch.setattr(instance.runtime, "prepare", instance.runtime.check)
    requests = []

    def execute(container, request):
        assert request["proof"]["sequence"] == read(journal)["sequence"]
        assert read(journal)["controller"]["pending"]["attempt"] == request["attempt"]
        assert read(journal)["state"] == "MAINTENANCE"
        assert container == request["proof"]["incarnation"]["container"]
        if request["operation"] == "initialize":
            intent = read(journal)["controller"]["intents"][request["intent"]["intent_id"]]
            assert intent["root_attempted"] is True
        requests.append(deepcopy(request))
        return {"version": 1, "nonce": request["nonce"], "attempt": request["attempt"],
                "operation": request["operation"], "uid": 1000, "pid": 22, "status": "OK",
                "results": [{"qid": qid, "status": "PURGED"} for qid in request["qids"]]}

    monkeypatch.setattr(instance.runtime, "execute", execute)
    instance.test_requests = requests
    return instance, docker, journal, path


def initialize(instance):
    return instance.initialize_scope(namespace="test", cache_scope="scope",
                                     intent_id="new-cache", vector_binding="vector-store-v1")


def test_controller_real_orchestration_init_recover_finish(controller):
    instance, docker, journal, _ = controller
    assert initialize(instance) == {"status": "ACTIVE", "intent_id": "new-cache"}
    first = read(journal)["controller"]["incarnation"]
    assert instance.test_requests[-1]["historical_root_attempted"] is False
    assert instance.test_requests[-1]["intent"]["root_attempted"] is True
    result = instance.recover_session_purge(
        namespace="test", cache_scope="scope", qids=[7, 7, 8])
    assert result["results"] == [{"qid": 7, "status": "PURGED"},
                                  {"qid": 8, "status": "PURGED"}]
    assert instance.test_requests[-1]["qids"] == [7, 8]
    second = read(journal)["controller"]["incarnation"]
    assert first["started"] != second["started"]
    assert instance.finish_maintenance()["status"] == "PUBLIC"
    assert instance.status()["launch_blocked"] is False
    assert instance.status()["recovery"] == result
    assert docker.rows[CONTAINER]["State"]["Running"] is True
    assert docker.rows[MAINTENANCE]["State"]["Running"] is False
    assert (Path(instance.manifest["data"]["path"]) / "operator.dat").read_bytes() == (
        b"persistent-existing-history")
    assert read(journal)["controller"]["pending"] is None


def test_controller_bootstrap_failure_resume_historical_attempt(controller, monkeypatch):
    instance, docker, journal, _ = controller
    execute = instance.runtime.execute

    def lost_reply(container, request):
        if request["operation"] == "initialize":
            docker.processes[999] = {
                "pid": 999, "ticks": 10000, "state": "S",
                "argv_sha256": instance._runtime_argv_hash()}
            raise op.OperatorRefusal("RUNTIME_FAILED_OUTCOME_UNKNOWN")
        return execute(container, request)
    monkeypatch.setattr(instance.runtime, "execute", lost_reply)
    with pytest.raises(op.OperatorRefusal, match="OUTCOME_UNKNOWN"):
        initialize(instance)
    assert instance.status()["pending"]["operation"] == "initialize"
    assert instance.status()["launch_blocked"] is True
    old_started = read(journal)["controller"]["incarnation"]["started"]
    monkeypatch.setattr(instance.runtime, "execute", execute)
    instance.resume_initialization(intent_id="new-cache")
    assert 999 not in docker.processes
    assert read(journal)["controller"]["incarnation"]["started"] != old_started
    assert instance.test_requests[-1]["historical_root_attempted"] is True
    assert instance.test_requests[-1]["intent"]["boot"] == (
        instance.test_requests[0]["intent"]["boot"] if instance.test_requests[0]["intent"]
        else read(journal)["controller"]["intents"]["new-cache"]["boot"])


def rewrite_manifest(controller, mutate):
    instance, _, _, path = controller
    value = json.loads(path.read_bytes())
    mutate(value)
    path.write_bytes(op._json(value))
    return value


def test_unknown_managed_writer_refuses_before_public_clean_stop(controller, monkeypatch):
    instance, docker, journal, _ = controller
    monkeypatch.setattr(op, "_host_writers", lambda allowed: {777: {"pid": 777}})
    with pytest.raises(op.OperatorRefusal, match="UNREGISTERED_MANAGED_WRITER"):
        initialize(instance)
    assert not any(action == "stop" for action, _ in docker.calls)
    assert read(journal)["state"] == "MAINTENANCE"


def test_finish_interruption_public_reachable_but_gate_persists(controller, monkeypatch):
    instance, docker, journal, _ = controller
    initialize(instance)
    execute = instance.runtime.execute

    def crash(container, request):
        if container == CONTAINER and request["operation"] == "validate":
            raise ControllerCrash()
        return execute(container, request)
    monkeypatch.setattr(instance.runtime, "execute", crash)
    with pytest.raises(ControllerCrash):
        instance.finish_maintenance()
    assert docker.rows[CONTAINER]["State"]["Running"] is True
    assert instance.status()["launch_blocked"] is True
    assert read(journal)["controller"]["stage"] == "finish_public_verify"
    with pytest.raises(op.OperatorRefusal, match="MAINTENANCE_GATE"):
        with instance._public_writer_admission():
            pytest.fail("must not admit during interrupted finish")
    old_start = docker.rows[CONTAINER]["State"]["StartedAt"]
    monkeypatch.setattr(instance.runtime, "execute", execute)
    instance.finish_maintenance()
    assert instance.status()["launch_blocked"] is False
    assert docker.rows[CONTAINER]["State"]["StartedAt"] != old_start


def test_public_admission_stable_gate_lock_registration_and_crash(controller, monkeypatch):
    instance, _, journal, path = controller
    rewrite_manifest(controller, lambda m: m["launchers"].update(
        writer_argv_sha256=["e" * 64]))
    instance.manifest, instance.digest = op._manifest(path, journal)
    receipt = read(journal)
    receipt["manifest"] = instance.digest
    (journal / "receipt.json").write_bytes(op._json(receipt))
    initialize(instance)
    instance.finish_maintenance()
    process = op._process
    host = {}
    monkeypatch.setattr(op, "_process", lambda pid: host.get(pid) or process(pid))
    monkeypatch.setattr(op, "_host_writers", lambda allowed: deepcopy(host))
    monkeypatch.setattr(op, "_writer_owner", lambda pid: None)
    with instance._public_writer_admission() as register:
        assert read(journal)["state"] == "MAINTENANCE"
        with pytest.raises(BlockingIOError):
            with op._Journal(journal, instance.digest):
                pytest.fail("launch admission must hold deployment lock")
        host[777] = {"pid": 777, "ticks": 77, "state": "T", "argv_sha256": "e" * 64}
        register(777)
    assert instance.status()["launch_blocked"] is False
    assert read(journal)["controller"]["writers"][0]["pid"] == 777
    with pytest.raises(ControllerCrash):
        with instance._public_writer_admission():
            raise ControllerCrash()
    assert instance.status()["launch_blocked"] is True


def test_concurrent_persistent_data_owners_refuse_before_settlement(controller):
    instance, docker, journal, _ = controller
    docker._run_server(MAINTENANCE)
    with pytest.raises(op.OperatorRefusal, match="CONCURRENT_DATA_OWNERS_HISTORY_UNSAFE"):
        initialize(instance)
    assert not any(action == "stop" for action, _ in docker.calls)
    assert read(journal)["state"] == "MAINTENANCE"
