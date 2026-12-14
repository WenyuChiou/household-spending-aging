"""Run the five paired-seed SQ3 arms on the pinned CBO path with vehicle-aware references."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from ctypes import windll
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from inspect import getsource
import json
from pathlib import Path
import sqlite3
import threading
import time

from prepare_vehicle_fuel import OUT, SEEDS, ext, load, rows, sha, write_json, write_rows
import price_guidance as guidance

gemma = ext.gemma
original_request = gemma.request
par = gemma.runtime.PARALLEL
market_ids = [(shift, mode) for mode in (0, 1) for shift in ext.SHIFTS]
temperature = 0.7
generation = {**gemma.OPTIONS, "temperature": temperature}
SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    key TEXT PRIMARY KEY, request TEXT NOT NULL, gallons REAL,
    proposed INTEGER, final_attempt_id INTEGER
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL, made_utc TEXT NOT NULL,
    request TEXT NOT NULL, http_status INTEGER, reply BLOB, error TEXT, elapsed REAL NOT NULL
);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def make_request(seed, household, quarter, price, history):
    ident = household["model_household"]
    key_seed = int.from_bytes(sha256(f"{seed}/{ident}/{quarter}".encode()).digest()[:4], "big")
    key_seed %= 2**31 - 1
    _, body, maximum = original_request(household, quarter, price, history)
    packet = json.loads(guidance.body_with_guidance(body))
    text = packet["messages"][0]["content"]
    boundary = "Seasonal reference at "
    count = int(household["owned_vehicles"])
    rate = float(household["empirical_purchase_probability"]) * 100
    context = (
        f"Vehicles owned at the starting interview: {count}. "
        f"In the household's survey group, {rate:.0f}% report buying gasoline this season. "
        "A zero reference means no regular gasoline purchases are planned. "
        "A household with no owned vehicle may still buy fuel on an occasional trip in a borrowed or rented car. "
        "If there is no support for an occasional purchase in its situation or history, choose zero. "
        "A lower price by itself does not create a trip. "
    )
    if text.count(boundary) != 1:
        raise ValueError("Unexpected saved gasoline prompt template")
    packet["messages"][0]["content"] = text.replace(boundary, context + boundary, 1)
    packet["options"] = {**generation, "seed": key_seed}
    payload = gemma.encode(packet)
    key = sha256((ident + "\n" + payload).encode()).hexdigest()
    return key, payload, maximum


def validate_reply(status, raw, maximum):
    if status != 200:
        raise ValueError(f"HTTP {status}")
    response = json.loads(raw)
    if (response.get("done") is not True or response.get("done_reason") != "stop"
            or response.get("model") != gemma.MODEL):
        raise ValueError("Unexpected model, unfinished response or token limit")
    obj = json.loads(response["message"]["content"])
    proposed = obj.get("gallons_x100") if isinstance(obj, dict) and set(obj) == {"gallons_x100"} else None
    if type(proposed) is not int:
        raise ValueError("Expected a single integer in gallons_x100")
    # The model proposes use. The household cannot spend beyond its fuel budget.
    return proposed, max(0, min(proposed, maximum)) / 100


class NativeRequests:
    """Persistent connections and a journal of each actual attempt and validated decision."""

    def __init__(self, port, output, seed, previous_counts):
        self.port = port
        self.output = output
        self.seed = seed
        self.previous_counts = previous_counts
        self.arm = None
        self.local = threading.local()
        self.connections = []
        self.start = time.monotonic()

    def close(self):
        for connection in self.connections:
            connection.close()

    def fetch(self, body):
        conn = getattr(self.local, "connection", None)
        if conn is None:
            conn = HTTPConnection("127.0.0.1", self.port, timeout=150)
            self.local.connection = conn
            self.connections.append(conn)
        try:
            conn.request("POST", "/api/chat", body=body.encode(), headers={
                "Content-Type": "application/json", "Connection": "keep-alive"
            })
            result = conn.getresponse()
            return result.status, result.read()
        except (HTTPException, OSError):
            conn.close()
            self.local.connection = None
            raise

    def call(self, body, maximum):
        attempts = []
        for attempt in range(2):
            timestamp, start = now(), time.monotonic()
            status, raw = None, None
            try:
                status, raw = self.fetch(body)
                amount, gallons = validate_reply(status, raw, maximum)
            except (HTTPException, OSError, ValueError, KeyError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                attempts.append((timestamp, body, status, raw, error, time.monotonic() - start))
                if isinstance(exc, (HTTPException, OSError)) or status in (408, 429, 500, 502, 503, 504):
                    if attempt == 0:
                        time.sleep(1)
                    continue
                # Give the identical seeded output extra room only if the model
                # hit the short response limit. Keep that attempt in the ledger.
                stopped_at_limit = False
                if status == 200 and raw:
                    try:
                        stopped_at_limit = json.loads(raw).get("done_reason") == "length"
                    except (ValueError, AttributeError):
                        pass
                if attempt == 0 and stopped_at_limit:
                    request = json.loads(body)
                    request["options"]["num_predict"] = 96
                    body = gemma.encode(request)
                    continue
                return attempts, None
            else:
                attempts.append((timestamp, body, status, raw, None, time.monotonic() - start))
                return attempts, (amount, gallons)
        return attempts, None

    def batch(self, port, ledger, pool, jobs):
        assert port == self.port
        accepted, pending = {}, {}
        with ledger:
            for key, (body, maximum) in jobs.items():
                old = ledger.execute("SELECT request, gallons FROM decisions WHERE key=?", (key,)).fetchone()
                if old is not None:
                    assert old[0] == body
                    if old[1] is not None:
                        assert 0 <= old[1] <= maximum / 100
                        accepted[key] = old[1]
                        continue
                else:
                    ledger.execute("INSERT INTO decisions(key,request) VALUES(?,?)", (key, body))
                pending[key] = body, maximum

        futures = {pool.submit(self.call, body, maximum): key
                   for key, (body, maximum) in pending.items()}
        failed = []
        for call in as_completed(futures):
            key = futures[call]
            evidence, result = call.result()
            with ledger:
                for event in evidence:
                    attempt = ledger.execute(
                        "INSERT INTO attempts(key,made_utc,request,http_status,reply,error,elapsed)"
                        " VALUES(?,?,?,?,?,?,?)", (key, *event)
                    )
                if result is None:
                    failed.append((key, evidence[-1][4]))
                    continue
                proposed, gallons = result
                updated = ledger.execute(
                    "UPDATE decisions SET gallons=?,proposed=?,final_attempt_id=? WHERE key=? AND gallons IS NULL",
                    (gallons, proposed, attempt.lastrowid, key),
                )
                assert updated.rowcount == 1
                accepted[key] = gallons
        if failed:
            raise RuntimeError(f"{len(failed)} unaccepted fuel outputs on seed {self.seed}. "
                               f"The ledger retains their last attempts: {failed[:5]}")
        assert len(accepted) == len(jobs)
        # One call to batch is one quarter, including quarters served from cache.
        prompt = json.loads(next(iter(jobs.values()))[0])
        quarter = prompt["messages"][0]["content"].split(" during ", 1)[1].split(".", 1)[0]
        current_accepted = ledger.execute("SELECT COUNT(*) FROM decisions WHERE gallons IS NOT NULL").fetchone()[0]
        progress = dict(updated_utc=now(), running_seed=self.seed, seed_number=SEEDS.index(self.seed) + 1,
                        aging_shift_pp=self.arm[0], price_feedback=bool(self.arm[1]), current_quarter=quarter,
                        completed_seeds=list(self.previous_counts), new_decisions_this_quarter=len(pending),
                        accepted_seed_decisions=current_accepted,
                        accepted_decisions=current_accepted + sum(self.previous_counts.values()),
                        seconds_in_this_session=round(time.monotonic() - self.start, 1),
                        temperature=temperature, ce_2026_read=False)
        write_json("progress.json", progress)
        print(json.dumps(progress), flush=True)
        return accepted


def remaining(design):
    accepted = {}
    for seed in SEEDS:
        folder = OUT / f"seed-{seed}"
        receipt = folder / "receipt.json"
        if receipt.exists():
            finished = load(receipt)
            assert finished["seed"] == seed and finished["design_sha256"] == design
            assert finished["household_rows"] == 80000 and finished["market_rows"] == 160
            for name, digest in finished["artifacts"].items():
                assert sha(folder / name) == digest, (folder, name)
            accepted[seed] = finished["unique_llm_decisions"]
    return accepted


def complete_one(seed, port, design, cohorts, design_hash, counts):
    folder = OUT / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    ledger_path = folder / "decisions.sqlite"
    router = NativeRequests(port, folder, seed, counts)
    gemma.request = lambda household, quarter, price, history: make_request(seed, household, quarter, price, history)
    gemma.decisions = router.batch
    markets, decisions = [], []
    try:
        with closing(sqlite3.connect(ledger_path, timeout=35)) as ledger, \
                closing(sqlite3.connect(":memory:")) as empty, \
                ThreadPoolExecutor(max_workers=par) as pool:
            ledger.execute("PRAGMA journal_mode=WAL")
            ledger.execute("PRAGMA synchronous=NORMAL")
            ledger.executescript(SCHEMA)
            empty.execute("CREATE TABLE decisions(key TEXT PRIMARY KEY, request TEXT, status INTEGER, raw BLOB, gallons REAL)")
            for shift, mode in market_ids:
                router.arm = shift, mode
                c = design["market_config"] if mode else {**design["market_config"], "price_coeff": 0.0}
                arm, people, reused_prior = ext.feedback(
                    shift, c, design["national_config"], design["market_reference"],
                    cohorts, empty, ledger, pool, port
                )
                assert reused_prior == 0 and len(arm) == 20 and len(people) == 10000
                for q in arm:
                    q.update(seed=seed, feedback=mode)
                for r in people:
                    r.update(seed=seed, feedback=mode, source="temperature_07_gemma")
                markets.extend(arm)
                decisions.extend(people)
            counts = ledger.execute(
                "SELECT COUNT(*), COUNT(gallons), SUM(CASE WHEN proposed/100.0 != gallons THEN 1 ELSE 0 END)"
                " FROM decisions"
            ).fetchone()
            assert counts[0] == counts[1] == len({r["request_key"] for r in decisions})
            requests = ledger.execute("SELECT COUNT(*), SUM(error IS NOT NULL) FROM attempts").fetchone()
            ledger.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        router.close()
    assert len(markets) == 160 and len(decisions) == 80000
    write_rows(folder / "market.csv", markets)
    write_rows(folder / "households.csv", decisions)
    evidence = dict(seed=seed, temperature=temperature, household_rows=len(decisions), market_rows=len(markets),
                    unique_llm_decisions=counts[1], budget_clips=counts[2], local_chat_requests=requests[0],
                    unaccepted_attempts=requests[1], design_sha256=design_hash, ce_2026_read=False,
                    artifacts={name: sha(folder / name) for name in ("market.csv", "households.csv", "decisions.sqlite")})
    write_json(f"seed-{seed}/receipt.json", evidence)
    print(json.dumps({"completed_seed": seed, **evidence}), flush=True)


def main():
    design_path = OUT / "design.json"
    design = load(design_path)
    assert design["run_seeds"] == list(SEEDS) and design["ce_2026_read"] is False
    assert design["model_digest"] == gemma.MODEL_DIGEST and design["temperature"] == temperature
    assert sha(Path(ext.__file__)) == design["existing_market_code_sha256"]
    for asset, digest in design["input_hashes"].items():
        assert sha(OUT / asset) == digest, asset
    request_rules = sha256((getsource(make_request) + getsource(validate_reply)).encode()).hexdigest()
    signature = {"request_rules_sha256": request_rules, "design_sha256": sha(design_path),
                 "guided_prompt_sha256": sha(Path(guidance.__file__)), "model_sha256": gemma.MODEL_DIGEST,
                 "generation_options": generation, "runtime_parallel": par}
    if (OUT / "execution.json").exists():
        committed = load(OUT / "execution.json")
        assert committed == signature, "Preserve the original request recipe when resuming"
    else:
        write_json("execution.json", signature)
    d_hash = signature["design_sha256"]
    counts = remaining(d_hash)
    if len(counts) == len(SEEDS):
        print(json.dumps({"completed_seeds": counts, "reason": "All five seed receipts already verify."}), flush=True)
        return
    cohorts = defaultdict(list)
    for row in rows(OUT / "vehicle-fuel-anchors.csv"):
        cohorts[row["quarter"]].append(row)
    assert list(cohorts) == list(ext.QUARTERS) and all(len(cohort) == 500 for cohort in cohorts.values())

    session = OUT / f"ollama-{time.time_ns()}"
    session.mkdir()
    conn = None
    proc = None
    # An execution-state request is scoped to this process lifetime.
    windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        proc, port = gemma.runtime.launch(session)
        gemma.wait_ready(port, session)
        conn = HTTPConnection("127.0.0.1", port, timeout=240)
        body = json.dumps({"model": gemma.MODEL, "keep_alive": "20m", "options": generation}).encode()
        conn.request("POST", "/api/generate", body=body, headers={"Content-Type": "application/json"})
        reply = conn.getresponse()
        preload = reply.read()
        (session / "preload.json").write_bytes(preload)
        assert reply.status == 200 and json.loads(preload)["done_reason"] == "load"
        conn.request("GET", "/api/ps")
        reply = conn.getresponse()
        resident = reply.read()
        (session / "resident.json").write_bytes(resident)
        assert reply.status == 200
        model = next(item for item in json.loads(resident)["models"] if item["digest"] == gemma.MODEL_DIGEST)
        print(json.dumps({"loaded_model": model.get("model"), "model_size": model.get("size"),
                          "size_in_vram": model.get("size_vram"), "workers": par, "completed_seeds": counts}), flush=True)
        for seed in SEEDS:
            if seed not in counts:
                complete_one(seed, port, design, cohorts, d_hash, counts)
                counts[seed] = load(OUT / f"seed-{seed}/receipt.json")["unique_llm_decisions"]
    finally:
        if conn:
            conn.close()
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=30)
        windll.kernel32.SetThreadExecutionState(0x80000000)
    assert set(counts) == set(SEEDS)
    write_json("run-completed.json", dict(completed_utc=now(), seeds=counts, temperature=temperature,
                                       verified_household_rows=400000, ce_2026_read=False))
    print(json.dumps({"completed": True, "model_decisions_by_seed": counts}), flush=True)


if __name__ == "__main__":
    main()


