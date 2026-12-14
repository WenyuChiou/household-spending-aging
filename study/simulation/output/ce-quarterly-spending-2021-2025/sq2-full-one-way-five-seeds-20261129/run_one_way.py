"""Rerun the eight-category one-way forecast for five paired seeds."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from ctypes import windll
from ctypes.wintypes import BOOL, DWORD, HANDLE
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
import argparse
import json
import math
import msvcrt
import sqlite3
import sys

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / "sq2-age-composition-v1/forward-2030"
SQ3 = OUT.parent / "sq3-vehicle-anchors-five-seeds-20261129"
sys.path.insert(0, str(BASE))
import run_joint_ensemble as precedent
from figure4 import REGIONS, report, sha

SEEDS = (42, 1729, 4099, 8191, 16381)
QUARTERS = tuple(precedent.QUARTERS)
SHIFTS = (0, 5, 10, 15)
WEIGHT_COLUMNS = {0:"S0_fixed_2025",**{i:f"S{i}_pp_by_2030" for i in SHIFTS[1:]}}
SQ1 = precedent.sq1
OPTIONS = {**SQ1.OPTIONS, "temperature": .7}
CORRECTION = "\nReturn a valid array with eight integers only. Each value must be between -100 and 150."
DATABASE = OUT / "model-decisions.sqlite"
EXPECTED = 50_000
SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, seed INTEGER NOT NULL, household TEXT NOT NULL, quarter TEXT NOT NULL,
    request TEXT NOT NULL, status INTEGER, reply BLOB, error TEXT, endpoint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS decisions (
    seed INTEGER NOT NULL, household TEXT NOT NULL, quarter TEXT NOT NULL,
    attempt INTEGER NOT NULL REFERENCES attempts(id), nominal_usd TEXT NOT NULL, scaled INTEGER NOT NULL,
    PRIMARY KEY (seed, household, quarter)
);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)


def hash_value(value):
    return sha256(packed(value).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    for retry in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if retry == 7:
                raise
            sleep(.1 * (retry + 1))


def weights_for_cohort(starts):
    design = read(SQ3 / "design.json")
    path = SQ3 / "vehicle-fuel-anchors.csv"
    assert not design["ce_2026_read"] and design["macro_path"]=="cbo"
    assert sha(path) == design["input_hashes"][path.name]
    result = {}
    totals = defaultdict(list)
    share65 = defaultdict(list)
    for row in SQ1.rows(path):
        q,h = row["quarter"],row["model_household"]
        assert q in QUARTERS and (q,h) not in result and row["region"] == starts[h].person["region"]
        weight = {i:float(row[name]) for i,name in WEIGHT_COLUMNS.items()}
        assert min(weight.values()) > 0
        result[q,h] = (row["region"],weight)
        for i,value in weight.items():
            totals[q,i].append(value)
            if int(starts[h].person["reference_person_age"]) >= 65:
                share65[q,i].append(value)
    assert set(result) == {(q,h) for q in QUARTERS for h in starts}
    fixed = math.fsum(share65[QUARTERS[0],0])
    for q in QUARTERS:
        for i in SHIFTS:
            assert math.isclose(math.fsum(totals[q,i]),1,abs_tol=1e-10)
            assert math.isclose(math.fsum(share65[q,i]),fixed+(int(q[:4])-2025)*i/500,abs_tol=1e-10)
    return result, sha(path), fixed


def inputs():
    paths,path_receipt = precedent.read_paths(BASE/"joint-paths-v1")
    archive = BASE/"joint-ensemble-v1"
    old = read(archive/"design.json")
    old_runtime = read(archive/"runtime.json")
    assert old["model"] == SQ1.MODEL and not old["ce_2026_holdout_read"]
    assert old["driver_sha256"] == path_receipt["drivers_sha256"]
    assert old["runner_sha256"] == sha(Path(precedent.__file__))
    assert len(QUARTERS)==20 and QUARTERS[0]=="2026 Q1" and QUARTERS[-1]=="2030 Q4"
    groups = precedent.select_profiles()
    starts,prices,queue = precedent.starting_states(groups,path_receipt)
    assert len(queue)==len(set(queue))==len(starts)==500
    path = paths["cbo"]
    archive_persons = {f.name.removesuffix(".accepted.json") for f in (archive/"cbo").glob("*.accepted.json")}
    assert archive_persons == set(starts)
    for h in queue:
        person=starts[h]
        history = [person.amounts[q] for q in precedent.ANCHOR_PERIODS]
        body,_,_,_ = precedent.decision(person,QUARTERS[0],path[QUARTERS[0]],start_driver(),history,prices)
        with (archive/"cbo"/f"{h}.jsonl").open(encoding="utf-8") as stream:
            first = json.loads(stream.readline())
        assert first["id"]=="2026 Q1" and first["request"]["messages"][0]["content"] == body, h
    weights,weight_sha,share = weights_for_cohort(starts)
    pins = dict(
        joint_ensemble_runner=sha(Path(precedent.__file__)), macro_driver=old["driver_sha256"],
        cbo_path=hash_value(path), starting_profiles=hash_value({
            h:(s.person,s.amounts,s.cap,s.income,s.saved_sha) for h,s in starts.items()}),
        population_weights=weight_sha,
        old_design=sha(archive/"design.json"), runtime_digest=old_runtime["digest"],
        renderer=sha(OUT/"figure4.py"))
    plan = dict(model=SQ1.MODEL, runtime_digest=old_runtime["digest"], temperature=.7,
                categories=list(SQ1.KEYS), quarters=list(QUARTERS), households=len(starts),
                seeds=list(SEEDS), accepted_target=EXPECTED, macro_path="cbo",
                initial_state="archived household histories from 2025 Q1 through 2025 Q4",
                inference_options={k:v for k,v in OPTIONS.items() if k!="seed"},
                seed_recipe="SHA-256 of experiment seed, household ID and quarter; explicit per-call Ollama seed",
                counterfactual="same forecast for every age mix within each seed, aggregated with different weights",
                age_shifts_pp=list(SHIFTS), fixed_65_plus_share=share,
                price_feedback=False, ce_2026_holdout_read=False, pins=pins)
    return starts,prices,queue,path,weights,plan,old_runtime


def start_driver():
    return {"cpi_ratio":1.0,"medical_ratio":1.0,"wage_ratio":1.0}


def base_request(seed, household, quarter, body):
    request_seed=int.from_bytes(sha256(f"sq2/{seed}/{household}/{quarter}".encode()).digest()[:4],"big") % (2**31-1)
    return dict(model=SQ1.MODEL, messages=[dict(role="user",content=body)],
                stream=False,think=False,keep_alive="20m",format=SQ1.ADJUST_FORMAT,
                options={**OPTIONS,"seed":request_seed})


def correction(payload):
    return {**payload,"messages":[{"role":"user","content":payload["messages"][0]["content"]+CORRECTION}]}


def decoded(raw, status):
    if status!=200:
        raise ValueError(f"Ollama HTTP {status}")
    response=json.loads(raw)
    if response.get("model")!=SQ1.MODEL or response.get("done") is not True or response.get("done_reason")!="stop":
        raise ValueError("Incomplete model result")
    values=json.loads(response["message"]["content"])
    if not isinstance(values,list) or len(values)!=8 or any(type(v) is not int or not -100<=v<=150 for v in values):
        raise ValueError("Expected eight signed integer percentages")
    if int(response["prompt_eval_count"]) >= OPTIONS["num_ctx"]-OPTIONS["num_predict"]:
        raise ValueError("Prompt consumed the reserved response context")
    return values


class Provider:
    def __init__(self, borrowed_port, borrowed_pid, baseline):
        self.port=borrowed_port
        self.owned=None
        self.baseline=baseline
        self.lock=Lock()
        self.kernel=windll.kernel32
        self.kernel.OpenProcess.argtypes=(DWORD,BOOL,DWORD)
        self.kernel.OpenProcess.restype=HANDLE
        self.kernel.WaitForSingleObject.argtypes=(HANDLE,DWORD)
        self.kernel.WaitForSingleObject.restype=DWORD
        self.kernel.CloseHandle.argtypes=(HANDLE,)
        self.kernel.CloseHandle.restype=BOOL
        self.shared=None
        self.mode="pending"
        if borrowed_pid is not None:
            self.shared=self.kernel.OpenProcess(0x00100000,False,borrowed_pid)
            if not self.shared:
                raise RuntimeError("Could not open the confirmed active SQ3 server process")
            self.mode="shared-sq3"
            self.confirm(borrowed_port,borrowed_pid)

    def alive(self):
        result=self.kernel.WaitForSingleObject(self.shared,0)
        if result not in (0,0x102):
            raise RuntimeError(f"Unexpected Windows process wait result {result}")
        return result==0x102

    def confirm(self,port,pid):
        status,v_raw = SQ1.ollama.request(port,"/api/version",timeout=5)
        resident_status, p_raw = SQ1.ollama.request(port,"/api/ps",timeout=5)
        models=json.loads(p_raw)["models"]
        assert status==resident_status==200 and json.loads(v_raw)["version"]==self.baseline["server_version"]
        model=next(r for r in models if r["name"]==SQ1.MODEL)
        assert model["digest"]==self.baseline["digest"] and model["context_length"]==OPTIONS["num_ctx"]
        assert model["size_vram"]==model["size"] > 0
        stamp=dict(verified_at=now(),port=port,pid=pid,mode=self.mode,
                   digest=model["digest"],context_length=model["context_length"])
        with (OUT/"provider-transitions.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(packed(stamp)+"\n")
        print(packed(stamp),flush=True)

    def ensure(self):
        with self.lock:
            if self.mode=="pending" or (self.mode=="shared-sq3" and not self.alive()):
                directory=OUT/f"ollama-{int(monotonic()*1000)}"
                directory.mkdir()
                self.owned,self.port=SQ1.launch(directory)
                self.mode="owned-sq2"
                actual=SQ1.ollama.verify_runtime(self.owned,self.port)
                assert {k:v for k,v in actual.items() if k!="pid"}=={
                    k:v for k,v in self.baseline.items() if k!="pid"}
                status,raw=SQ1.ollama.request(
                    self.port,"/api/generate",
                    packed(dict(model=SQ1.MODEL,keep_alive="20m",options=OPTIONS)).encode(),timeout=260)
                assert status==200 and json.loads(raw).get("done_reason")=="load"
                self.confirm(self.port,self.owned.pid)
            if self.owned and self.owned.poll() is not None:
                raise RuntimeError("SQ2 Ollama exited during the run")
            return self.port,self.mode

    def close(self):
        if self.owned and self.owned.poll() is None:
            self.owned.terminate()
            self.owned.wait(timeout=30)
        if self.shared:
            self.kernel.CloseHandle(self.shared)


def connection():
    db=sqlite3.connect(DATABASE,timeout=30)
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA synchronous=FULL")
    return db


def infer(db, provider, key, payload, reference, cap):
    error=None
    for candidate in (payload,correction(payload)):
        request=packed(candidate)
        for retry in range(2):
            port,endpoint=provider.ensure()
            status=None
            raw=None
            try:
                status,raw=SQ1.ollama.request(port,"/api/chat",request.encode(),timeout=150)
            except OSError as exc:
                error=f"{type(exc).__name__}: {exc}"
                with db:
                    db.execute("INSERT INTO attempts(seed,household,quarter,request,status,reply,error,endpoint)"
                               " VALUES(?,?,?,?,?,?,?,?)",(*key,request,None,None,error,endpoint))
                if retry:
                    raise
                sleep(1)
                continue
            try:
                values=decoded(raw,status)
            except (ValueError,TypeError,KeyError) as exc:
                error=str(exc)
                with db:
                    db.execute("INSERT INTO attempts(seed,household,quarter,request,status,reply,error,endpoint)"
                               " VALUES(?,?,?,?,?,?,?,?)",(*key,request,status,raw,error,endpoint))
                if status in (429,500,502,503,504) and not retry:
                    sleep(1)
                    continue
                if status!=200:
                    raise RuntimeError(f"{key}: {error}") from exc
                break
            amounts,scaled=precedent.project(reference,values,cap)
            assert len(amounts)==8 and min(amounts)>=0 and sum(amounts)<=cap+1e-7
            with db:
                attempt=db.execute("INSERT INTO attempts(seed,household,quarter,request,status,reply,error,endpoint)"
                                   " VALUES(?,?,?,?,?,?,?,?)",(*key,request,status,raw,None,endpoint)).lastrowid
                db.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?)",(*key,attempt,packed(amounts),int(scaled)))
            return amounts
    raise RuntimeError(f"{key}: no accepted reply from the original two schema attempts ({error})")


def trajectory(seed, household, start, path, prices, provider, require_complete=False):
    history=[start.amounts[q] for q in precedent.ANCHOR_PERIODS]
    previous=start_driver()
    completed={}
    with closing(connection()) as db:
        existing={q:(request,reply,status,encoded,scaled) for q,request,reply,status,encoded,scaled in db.execute(
            "SELECT d.quarter,a.request,a.reply,a.status,d.nominal_usd,d.scaled FROM decisions d "
            "JOIN attempts a ON d.attempt=a.id WHERE d.seed=? AND d.household=?", (seed,household))}
        if require_complete:
            assert set(existing)==set(QUARTERS)
        for quarter in QUARTERS:
            driver=path[quarter]
            body,reference,cap,_=precedent.decision(start,quarter,driver,previous,history,prices)
            ask=base_request(seed,household,quarter,body)
            key=(seed,household,quarter)
            if quarter in existing:
                request,reply,status,encoded,scaled=existing[quarter]
                assert request in (packed(ask),packed(correction(ask))),key
                values=decoded(reply,status)
                amounts,was_scaled=precedent.project(reference,values,cap)
                assert (packed(amounts),int(was_scaled))==(encoded,scaled),key
            else:
                assert not require_complete
                amounts=infer(db,provider,key,ask,reference,cap)
            assert len(amounts)==8 and all(math.isfinite(x) for x in amounts)
            assert min(amounts)>=0 and sum(amounts)<=cap+1e-7
            completed[quarter]=math.fsum(amounts)
            history.append(amounts)
            previous=driver
    return completed


def progress(phase, started, provider, household=None, seed=None):
    with closing(connection()) as db:
        counts={str(k):int(n) for k,n in db.execute("SELECT seed, COUNT(*) FROM decisions GROUP BY seed")}
        attempts=db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    count=sum(counts.values())
    info=dict(status=phase,updated_utc=now(),seed=seed,last_household=household,accepted=count,expected=EXPECTED,
              attempts=attempts,per_seed=counts,backend=provider.mode if provider else "closed",
              seconds=round(monotonic()-started,2),ce_2026_holdout_read=False)
    try:
        write(OUT/"progress.json",info)
    except PermissionError as exc:
        print(packed({**info,"progress_update_error":str(exc)}),flush=True)
    return info


def run(data, borrowed_port, borrowed_pid):
    starts,prices,queue,path,weights,plan,baseline=data
    design=OUT/"design.json"
    if design.exists():
        assert read(design)==plan,"The pinned experiment inputs changed"
    else:
        write(design,plan)
    with closing(connection()) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        db.commit()
    kernel=windll.kernel32
    kernel.SetThreadExecutionState(0x80000001)
    provider=None
    started=monotonic()
    try:
        provider=Provider(borrowed_port,borrowed_pid,baseline)
        provider.ensure()
        progress("running",started,provider)
        pilot=tuple((SEEDS[0],h) for h in precedent.PILOT)
        pilot_ids=set(precedent.PILOT)
        jobs=[*pilot,*((s,h) for s in SEEDS for h in queue if s!=SEEDS[0] or h not in pilot_ids)]
        assert len(jobs)==2500 and len(set(jobs))==len(jobs)
        i=0
        with ThreadPoolExecutor(max_workers=SQ1.PARALLEL) as pool:
            while i<len(jobs):
                _,mode=provider.ensure()
                size=1 if mode=="shared-sq3" or i<4 else SQ1.PARALLEL
                chunk=jobs[i:i+size]
                work=[pool.submit(trajectory,s,h,starts[h],path,prices,provider) for s,h in chunk]
                for (s,h),future in zip(chunk,work,strict=True):
                    future.result()
                    i+=1
                    state=progress("running",started,provider,h,s)
                    if i<=4 or i%10==0 or i==len(jobs):
                        print(packed(state),flush=True)
        state=progress("verifying",started,provider)
        assert state["accepted"]==EXPECTED
        assert list(sorted(state["per_seed"].values()))==[10000]*5
        audited={}
        for s,h in jobs:
            for q,value in trajectory(s,h,starts[h],path,prices,None,require_complete=True).items():
                audited[s,q,h]=value
        figure=report(SEEDS,QUARTERS,audited,weights,OUT,sha(design))
        completion=progress("completed",started,provider)
        write(OUT/"completion.json",{**completion,"figure_receipt_sha256":sha(OUT/"figure-receipt.json")})
        print(packed(figure),flush=True)
    except Exception as exc:
        state=progress("interrupted",started,provider)
        write(OUT/"interruption.json",{**state,"reason":f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        if provider:
            provider.close()
        kernel.SetThreadExecutionState(0x80000000)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("check","run"))
    parser.add_argument("--borrow-port",type=int)
    parser.add_argument("--borrow-pid",type=int)
    parser.add_argument("--resume-owned",action="store_true")
    args=parser.parse_args()
    data=inputs()
    if args.mode=="check":
        write(OUT/"preflight.json",data[5])
        print(packed(data[5]),flush=True)
        return
    if args.resume_owned:
        assert args.borrow_port is None and args.borrow_pid is None
        assert (OUT/"design.json").is_file() and DATABASE.is_file()
    else:
        assert args.borrow_port and args.borrow_pid,"Use the confirmed SQ3 loopback listener"
    assert (OUT/"preflight.json").is_file() and read(OUT/"preflight.json")==data[5]
    with (OUT/"campaign.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        run(data,args.borrow_port,args.borrow_pid)


if __name__=="__main__":
    main()
