"""Resume exactly one terminal Winsock resource failure using persistent loopback HTTP."""
from argparse import ArgumentParser
from contextlib import closing
from hashlib import sha256
import http.client
import json
from pathlib import Path
import shutil
import sqlite3
import threading

import extend_spending as campaign
from extend_spending import gemma

FAILED_KEY = "c3a2ece6a8213ce0e586ea243a9bfd017d928a256e516e17e94b3c5719d894b4"
FAILED_LOG_SHA = "c342c7e49ca999748b738b273440a739c8327186dc70acc3923e8e807037811c"
FAILED_ID = "8115a944afd347228968562b5dac3a76"
LOCAL = threading.local()
CONNECTIONS = []


def fetch(port, body):
    connection = getattr(LOCAL, "connection", None)
    if connection is None:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        LOCAL.connection = connection
        CONNECTIONS.append(connection)
    try:
        connection.request("POST", "/api/chat", body.encode(),
                           {"Content-Type": "application/json", "Connection": "keep-alive"})
        response = connection.getresponse()
        return response.status, response.read()
    except Exception:
        connection.close()
        raise


def prepare(source, output):
    log = Path.home() / ".codex/maintenance/test-logs" / f"{FAILED_ID}.log"
    receipts = campaign.rule.load_json(log.with_suffix(".json"))
    content = log.read_bytes()
    assert receipts["exit_code"] == receipts["wrapper_exit_code"] == 1
    assert sha256(content).hexdigest() == receipts["log_sha256"] == FAILED_LOG_SHA
    assert FAILED_KEY.encode() in content and b"OSError(10055," in content
    assert not (source/"receipt.json").exists() and not output.exists()
    original = source / "decisions.sqlite"
    with closing(sqlite3.connect(original.resolve().as_uri()+"?mode=ro", uri=True)) as saved:
        pending = saved.execute("SELECT key,request,status,raw FROM decisions WHERE gallons IS NULL").fetchall()
        assert len(pending) == 1 and pending[0][0] == FAILED_KEY and pending[0][2:] == (None,None)
        assert saved.execute("SELECT COUNT(*) FROM decisions WHERE gallons IS NOT NULL").fetchone()[0] == 15603
        output.mkdir()
        shutil.copyfile(source/"design.json", output/"design.json")
        with closing(sqlite3.connect(output/"decisions.sqlite")) as resumed:
            saved.backup(resumed)
            with resumed:
                removed = resumed.execute(
                    "DELETE FROM decisions WHERE key=? AND gallons IS NULL AND status IS NULL AND raw IS NULL",
                    (FAILED_KEY,))
                assert removed.rowcount == 1
    campaign.rule.write_json(output/"TRANSPORT-RECOVERY.json", dict(
        failed_terminal_receipt=str(log.with_suffix(".json")), failed_log_sha256=FAILED_LOG_SHA,
        failed_sqlite_sha256=campaign.rule.hash_file(original), preserved_accepted_responses=15603,
        unresolved_key=FAILED_KEY, exact_request=json.loads(pending[0][1]),
        original_delivery="unknown", replacement_authorized_once=True,
        correction="Persistent local HTTP per worker instead of a new socket for every request",
        no_automatic_retry=True))
    print(gemma.encode(dict(preserved_accepted_responses=15603, unresolved_request=FAILED_KEY,
                            original_delivery="unknown", transport="persistent_loopback")), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.out.resolve())
    gemma.fetch = fetch
    try:
        campaign.run(args.out.resolve(), False, 11434)
    finally:
        for connection in CONNECTIONS:
            connection.close()
