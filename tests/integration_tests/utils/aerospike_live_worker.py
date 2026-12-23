"""Application writer for the explicitly enrolled AP integration test."""

from datetime import timedelta
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import uuid


def admit(request, operator):
    from gptcache.manager.scalar_data.aerospike_operator import _Journal, _host_boot, _process

    # Release the shared lock before connecting so recovery can exclude this writer.
    with (Path(request["journal"]) / "lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        status = _Journal.status(request["journal"])
        assert status["state"] == "PUBLIC" and not status["launch_blocked"]
        receipt = json.loads((Path(request["journal"]) / "receipt.json").read_text())
        info = os.fstat(lock.fileno())
        assert [info.st_dev, info.st_ino] == receipt["lock"]
        process = _process(os.getpid())
        identity = {key: process[key] for key in ("pid", "ticks", "argv_sha256")}
        identity.update(boot=_host_boot(), uid=os.getuid())
        assert identity in receipt["controller"]["writers"]
        assert receipt["manifest"] == operator.digest
    print("AEROSPIKE_LIVE_ADMITTED", flush=True)


def run(storage, request):
    from gptcache.manager.scalar_data.base import CacheData

    scenario = request["scenario"]
    if scenario == "seed":
        question = "recovery-" + uuid.uuid4().hex
        qid, = storage.batch_insert([CacheData(question, "answer", session_id=question)])
        dto = storage.get_data_by_id(qid)
        assert dto.answers[0].answer == "answer"
        return {"qid": qid, "sid": dto.session_id[0].id}

    qid = request["qid"]
    if scenario == "inspect":
        record = storage._read("q", qid)
        return {
            "state": record[1]["state"] if record else None,
            "sessions": sorted(row.id for row in storage.list_sessions(key=qid)),
            "child_present": storage._read("s", request["sid"]) is not None,
        }
    marker = Path(request["marker"])
    if scenario == "pause":
        original = storage._insert

        def pause_after_admission(kind, identity, bins):
            if kind == "s":
                assert storage._read("q", qid)[1]["adm"] == 1
                marker.touch()
                time.sleep(90)
                raise AssertionError("Recovery did not terminate the admitted writer")
            return original(kind, identity, bins)

        storage._insert = pause_after_admission
        storage.add_session(qid, "paused", "recovery")
        raise AssertionError("Append did not pause")

    assert scenario == "mark"
    deadline = time.monotonic() + 25
    while not marker.exists():
        assert time.monotonic() < deadline, "Writer did not reach the admission pause"
        time.sleep(0.02)
    storage.mark_deleted([qid])
    assert storage._read("q", qid)[1]["adm"] == 1
    return {}


def main():
    from gptcache.manager.scalar_data.aerospike_operator import DockerMaintenanceOperator

    request = json.loads(sys.stdin.readline())
    operator = DockerMaintenanceOperator.from_manifest(request["manifest"], journal_dir=request["journal"])
    admit(request, operator)

    from aerospike_sdk.policy import Behavior, Settings, SystemSettings, TransactionSettings
    from aerospike_sdk.sync import ClusterDefinition
    from gptcache.manager import CacheBase

    definition = ClusterDefinition("127.0.0.1", operator.manifest["public_port"])
    definition.using_services_alternate(False).with_strict_config()
    definition.with_system_settings(SystemSettings(transactions=TransactionSettings(
        implicit_batch_write_transactions=False)))
    storage = CacheBase(
        "aerospike", cluster_definition=definition, namespace=operator.manifest["namespace"],
        cache_scope=request["scope"],
        behavior=Behavior.DEFAULT.derive_with_changes(
            "gptcache_live_worker", reads_query=Settings(total_timeout=timedelta(seconds=3))),
    )
    try:
        storage.create()
        result = run(storage, request)
    finally:
        storage.close()
    print("AEROSPIKE_LIVE_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
