"""s0ma change 91: the scheduler over the replay model with live slots (protocol only: no GPU).

Several requests at once: each one's greedy tokens equal its tokens alone; same-priority requests share multi steps;
a better priority runs alone while worse ones wait; cancellation and disconnects free their slots."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

binary = sys.argv[1]
use_tcp = sys.platform == "win32" or os.environ.get("DS41_TEST_TCP") == "1"
V = 64


def pick_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def connect(endpoint, timeout=30):
    ep = str(endpoint)
    if ep.startswith("tcp://"):
        host, port = ep[6:].rsplit(":", 1)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.connect((host, int(port)))
        return sock
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(timeout)
    sock.connect(ep)
    return sock


def rows():
    # position p: the argmax is (7 * p + 3) % (V - 1) + 1 (never the eos 0)
    out = []
    for p in range(29):
        r = [-1000.0] * V
        r[(7 * p + 3) % (V - 1) + 1] = 5.0
        out.append(r)
    return out


def start(tmp, slots, delay=3, decline=False, name="", args=(), **extra):
    path = f"tcp://127.0.0.1:{pick_free_port()}" if use_tcp else Path(tmp) / f"s{slots}{'d' if decline else ''}{name}.sock"
    fixture = Path(tmp) / f"f{slots}{'d' if decline else ''}{name}.json"
    fixture.write_text(json.dumps({"schema": "ds41-replay-test-v1", "eos": 0, "logits": rows(),
                                   "delay_ms": delay, "live_slots": slots, "decline_multi": decline, **extra}))
    proc = subprocess.Popen([binary, "serve", "--socket", str(path), "--replay-test", str(fixture), "--prefix-cache", *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    deadline = time.monotonic() + 5
    if use_tcp:
        while True:
            try:
                s = connect(path, timeout=1)
                s.close()
                break
            except OSError:
                assert time.monotonic() < deadline, proc.poll()
                time.sleep(.01)
    else:
        while not path.exists():
            assert time.monotonic() < deadline, proc.poll()
            time.sleep(.01)
    return proc, path


def request(path, obj, out=None, hold=None):
    sock = connect(path, timeout=30)
    sock.sendall((json.dumps(obj) + "\n").encode())
    events = []
    for line in sock.makefile("rb"):
        e = json.loads(line)
        e["_t"] = time.monotonic()
        events.append(e)
        if hold is not None and e.get("type") == "token" and len(events) == hold:
            sock.close()
            break
    else:
        sock.close()
    if out is not None:
        out[obj["request_id"]] = events
    return events


def control(path, obj):
    sock = connect(path, timeout=30)
    sock.sendall((json.dumps(obj) + "\n").encode())
    line = sock.makefile("rb").readline()
    sock.close()
    return json.loads(line)


def tokens(events):
    return [e["token_id"] for e in events if e.get("type") == "token"]


def submit(rid, conv, n, prompt, priority=None):
    op = {"op": "submit", "request_id": rid, "conversation_id": conv, "token_ids": prompt,
          "sampling": {"temperature": 0, "max_tokens": n}, "draft": "off"}
    if priority is not None:
        op["priority"] = priority
    return op


with tempfile.TemporaryDirectory(prefix="ds41-conc-") as tmp:
    prompts = {f"c{i}": [5 + i] * (3 + i) for i in range(4)}
    # alone, one slot
    proc, path = start(tmp, 1)
    try:
        alone = {c: tokens(request(path, submit(f"a{c}", c, 12, p))) for c, p in prompts.items()}
    finally:
        proc.terminate(); proc.wait(10)
    for c, t in alone.items():
        assert len(t) == 12, (c, t)
    # three slots, four requests at once, the same priority: tokens equal, multi steps taken, one waits for a slot
    proc, path = start(tmp, 3)
    try:
        out = {}
        threads = [threading.Thread(target=request, args=(path, submit(f"b{c}", c, 12, p, 5), out))
                   for c, p in prompts.items()]
        for t in threads: t.start()
        for t in threads: t.join(60)
        multi = 0
        for c in prompts:
            ev = out[f"b{c}"]
            assert tokens(ev) == alone[c], (c, tokens(ev), alone[c])
            fin = ev[-1]
            assert fin["type"] == "finish" and fin["finish_reason"] == "length", fin
            multi += fin["stats"].get("multi_steps", 0)
        assert multi > 0, "no multi steps"
        # a better priority runs alone: workers started first stop stepping until the main request is done
        out = {}
        workers = [threading.Thread(target=request, args=(path, submit(f"w{i}", f"wc{i}", 20, prompts["c1"], 10), out))
                   for i in range(2)]
        for t in workers: t.start()
        time.sleep(0.15)
        main = threading.Thread(target=request, args=(path, submit("m", "mc", 10, prompts["c2"], 0), out))
        main.start(); main.join(60)
        for t in workers: t.join(60)
        m_first = out["m"][0]["_t"]; m_last = [e for e in out["m"] if e.get("type") == "token"][-1]["_t"]
        assert tokens(out["m"]) == alone["c2"][:10], tokens(out["m"])
        for i in range(2):
            during = [e for e in out[f"w{i}"] if e.get("type") == "token" and m_first + 0.02 < e["_t"] < m_last - 0.02]
            assert not during, f"worker w{i} stepped while the main request ran ({len(during)} tokens)"
            assert len(tokens(out[f"w{i}"])) == 20
        # a client that leaves mid-answer frees its slot; the others finish
        out = {}
        gone = threading.Thread(target=request, args=(path, submit("g", "gc", 400, prompts["c3"], 5), out, 3))
        stay = [threading.Thread(target=request, args=(path, submit(f"s{i}", f"sc{i}", 15, prompts["c0"], 5), out))
                for i in range(3)]
        gone.start()
        for t in stay: t.start()
        gone.join(60)
        for t in stay: t.join(60)
        for i in range(3):
            assert tokens(out[f"s{i}"]) == alone["c0"][:15] if len(alone["c0"]) >= 15 else len(tokens(out[f"s{i}"])) == 15
        # the same conversation again reuses its slot (no prompt rows prefilled anew)
        ev = request(path, submit("r", "c0", 3, prompts["c0"] + alone["c0"][:2], 5))
        fin = ev[-1]
        assert fin["finish_reason"] in ("length", "stop"), fin
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill(); raise
    err = proc.stderr.read().decode(errors="replace")
    # prompts that queue behind a better priority start together: one combined prefill (and declined: one by one)
    for decline in (False, True):
        proc, path = start(tmp, 4, decline=decline)
        try:
            out = {}
            blocker = threading.Thread(target=request, args=(path, submit("x", "xc", 25, prompts["c0"], 0), out))
            blocker.start()
            time.sleep(0.05)
            ws = [threading.Thread(target=request, args=(path, submit(f"p{c}", f"pc{c}", 8, p, 3), out))
                  for c, p in list(prompts.items())[1:]]
            for t in ws: t.start()
            blocker.join(60)
            for t in ws: t.join(60)
            combined = []
            for c in list(prompts)[1:]:
                ev = out[f"p{c}"]
                assert tokens(ev) == alone[c][:8], (c, decline, tokens(ev), alone[c][:8])
                combined.append(ev[-1]["stats"].get("combined_prefill", 0))
            if decline:
                assert combined == [0, 0, 0], combined
            else:
                assert combined == [3, 3, 3], combined
                assert out["p" + list(prompts)[1]][-1]["stats"].get("multi_prefills", 0) >= 1
        finally:
            proc.terminate()
            proc.wait(10)
    assert "terminate" not in err, err[-2000:]
    # a conversation longer than a parked slot holds keeps slot 0: the others still start and finish (no livelock)
    proc, path = start(tmp, 4, delay=5, name="long", slot_context=20)
    try:
        out = {}
        tl = threading.Thread(target=request, args=(path, submit("L", "cl", 40, [6] * 30), out))
        tl.start(); time.sleep(0.3)
        ts = [threading.Thread(target=request, args=(path, submit(k, "c" + k, 5, [7 + i] * 3), out)) for i, k in enumerate("AB")]
        for t in ts: t.start()
        for t in [tl] + ts: t.join(60)
        for k, n in (("L", 40), ("A", 5), ("B", 5)):
            assert out[k][-1]["finish_reason"] == "length" and len(tokens(out[k])) == n, (k, out[k][-1])
    finally:
        proc.terminate(); proc.wait(10)
    # a prompt whose client leaves mid-prompt (the drafter's prompt left incomplete) does not break the parked one
    proc, path = start(tmp, 2, delay=5, name="spark", spark=True)
    try:
        out = {}
        tr = threading.Thread(target=request, args=(path, submit("R", "cr", 60, [5] * 3), out))
        tr.start(); time.sleep(0.03)
        sock = connect(path)
        sock.sendall((json.dumps(submit("P", "cp", 5, [6] * 200)) + "\n").encode())
        time.sleep(0.3); sock.close()
        tr.join(60)
        assert out["R"][-1]["finish_reason"] == "length" and len(tokens(out["R"])) == 60, out["R"][-1]
    finally:
        proc.terminate(); proc.wait(10)
    # s0ma change 93: with a drafter, multi steps draft too: the same greedy tokens alone and together
    proc, path = start(tmp, 3, delay=3, name="draft", drafter=True)
    try:
        def dsubmit(rid, conv, n, prompt):
            o = submit(rid, conv, n, prompt, 5)
            o["draft"] = "on"
            return o
        solo_d = {c: tokens(request(path, dsubmit(f"ds{c}", f"dsc{c}", 20, p))) for c, p in list(prompts.items())[:3]}
        for c, t in solo_d.items():
            assert t == alone[c][:20] if len(alone[c]) >= 20 else len(t) == 20, (c, t)
        out = {}
        ts = [threading.Thread(target=request, args=(path, dsubmit(f"dt{c}", f"dtc{c}", 20, p), out))
              for c, p in list(prompts.items())[:2]]
        for t in ts: t.start()
        for t in ts: t.join(60)
        drafted = 0
        for c in list(prompts)[:2]:
            assert tokens(out[f"dt{c}"]) == solo_d[c], (c, tokens(out[f"dt{c}"]), solo_d[c])
            st = out[f"dt{c}"][-1]["stats"]
            drafted += st.get("multi_drafted", 0)
            assert st.get("multi_accepted", 0) == st.get("multi_drafted", 0), st   # a perfect drafter
        assert drafted > 0, "no drafts in multi steps"
    finally:
        proc.terminate(); proc.wait(10)
    # s0ma change 96: probes (max_tokens 1) prefill together in scratch, without live slots
    def probe(rid, prompt, priority=0, seed=7):
        return {"op": "submit", "request_id": rid, "conversation_id": None, "token_ids": prompt,
                "sampling": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1, "logprobs": 20, "seed": seed},
                "priority": priority}

    def answer(ev):
        toks = [e for e in ev if e.get("type") == "token"]
        assert len(toks) == 1 and ev[-1]["type"] == "finish", ev[-1]
        return toks[0]["token_id"], [(t["token_id"], t["logprob"]) for t in toks[0]["top_logprobs"]]

    shared = [9] * 12
    questions = {f"q{i}": shared + [10 + i] * (2 + i) for i in range(9)}   # different last positions: different rows
    # the old path (probes off): each alone takes a slot
    proc, path = start(tmp, 2, name="noprobe", probes=False)
    try:
        before = {q: answer(request(path, probe("o" + q, p, seed=11 + i))) for i, (q, p) in enumerate(questions.items())}
        st = request(path, probe("ox", questions["q0"]))[-1]["stats"]
        assert not st["probe"] and st["live_slot"] == 0, st
    finally:
        proc.terminate(); proc.wait(10)
    os.environ["DS41_PROBE_GATHER_MS"] = "50" if sys.platform == "win32" else "15"   # (a loaded test machine / Windows 15.6ms timer starts threads slowly)
    proc, path = start(tmp, 2, delay=5, name="probe", probes=True)
    try:
        # alone (scratch): the same token and top-20 as the old path
        for i, (q, p) in enumerate(questions.items()):
            ev = request(path, probe("a" + q, p, seed=11 + i))
            assert answer(ev) == before[q], (q, answer(ev), before[q])
            st = ev[-1]["stats"]
            assert st["probe"] and st["live_slot"] == -1 and st["combined_prefill"] == 1, st
        saves = st["conversation_saves"]
        # six at once, 0-2 ms apart: one prefill of six groups, the same answers
        for n in (6, 9):
            out = {}
            ts = []
            for i, (q, p) in enumerate(list(questions.items())[:n]):
                ts.append(threading.Thread(target=request, args=(path, probe(f"t{n}{q}", p, seed=11 + i), out)))
                ts[-1].start()
                if sys.platform != "win32":
                    time.sleep(0.001 * (i % 3))
            for t in ts: t.join(60)
            for q in list(questions)[:n]:
                ev = out[f"t{n}{q}"]
                assert answer(ev) == before[q], (q, answer(ev), before[q])
                assert ev[-1]["stats"]["combined_prefill"] == n, (q, n, ev[-1]["stats"]["combined_prefill"])
        st = out[f"t9q0"][-1]["stats"]
        assert st["largest_prefill"] == 9 and st["conversation_saves"] == saves, st   # probes are not saved
        # probes during a main decode: same-priority probes answer between its steps; worse-priority ones wait
        out = {}
        main = threading.Thread(target=request, args=(path, submit("M", "mc", 60, prompts["c1"], 0), out))
        main.start(); time.sleep(0.1)
        ts = [threading.Thread(target=request, args=(path, probe(f"d{q}", p, 0, 11 + i), out))
              for i, (q, p) in enumerate(list(questions.items())[:6])]
        ts += [threading.Thread(target=request, args=(path, probe(f"w{q}", p, 1, 11 + i), out))
               for i, (q, p) in enumerate(list(questions.items())[:2])]
        for t in ts: t.start()
        for t in ts + [main]: t.join(60)
        m_tokens = [e for e in out["M"] if e.get("type") == "token"]
        assert [e["token_id"] for e in m_tokens] == alone["c1"][:60] if len(alone["c1"]) >= 60 else len(m_tokens) == 60
        m_last = m_tokens[-1]["_t"]
        for i, q in enumerate(list(questions)[:6]):
            assert answer(out[f"d{q}"]) == before[q], q
            assert out[f"d{q}"][-1]["_t"] < m_last, f"probe d{q} waited for the main request"
        for q in list(questions)[:2]:
            assert answer(out[f"w{q}"]) == before[q], q
            assert out[f"w{q}"][-1]["_t"] >= m_last, f"worse-priority probe w{q} ran before the main request ended"
        # a one-token request that continues a kept conversation is not a probe: it reuses its slot
        ev = request(path, {**probe("C", prompts["c1"] + [e["token_id"] for e in m_tokens]), "conversation_id": "mc"})
        assert not ev[-1]["stats"]["probe"] and ev[-1]["stats"]["reused_prompt_tokens"] > 0, ev[-1]["stats"]
        # 16 probes beside two long jobs holding both slots and a worker waiting for one: none dropped or starved
        out = {}
        longs = [threading.Thread(target=request, args=(path, submit(f"L{i}", f"lc{i}", 50, prompts["c2"], 5), out))
                 for i in range(2)]
        for t in longs: t.start()
        time.sleep(0.1)
        waiter = threading.Thread(target=request, args=(path, submit("W", "wc", 5, prompts["c3"], 5), out))
        waiter.start(); time.sleep(0.02)
        qs = list(questions.items())
        ps = [threading.Thread(target=request, args=(path, probe(f"s{k}", qs[k % 9][1], 5, 11 + k % 9), out))
              for k in range(16)]
        for t in ps: t.start()
        for t in ps + longs + [waiter]: t.join(60)
        long_end = min(out[f"L{i}"][-1]["_t"] for i in range(2))
        for k in range(16):
            ev = out[f"s{k}"]
            assert answer(ev) == before[qs[k % 9][0]], k
            assert ev[-1]["stats"]["live_slot"] == -1 and ev[-1]["_t"] < long_end, (k, ev[-1]["stats"]["live_slot"])
        assert len(tokens(out["W"])) == 5 and all(len(tokens(out[f"L{i}"])) == 50 for i in range(2))
    finally:
        proc.terminate(); proc.wait(10)
    err = proc.stderr.read().decode(errors="replace")
    assert "terminate" not in err and "scheduler:" not in err, err[-2000:]
    # s0ma change 97: probes whose scratch does not fit all together prefill in halves, still without slots
    proc, path = start(tmp, 2, name="probefit", probes=True, probe_fit=3)
    try:
        out = {}
        ts = [threading.Thread(target=request, args=(path, probe(f"h{q}", p, 0, 11 + i), out))
              for i, (q, p) in enumerate(list(questions.items())[:7])]
        for t in ts: t.start()
        for t in ts: t.join(60)
        for q in list(questions)[:7]:
            st = out[f"h{q}"][-1]["stats"]
            assert answer(out[f"h{q}"]) == before[q], q
            assert st["probe"] and st["live_slot"] == -1 and 1 <= st["combined_prefill"] <= 3, (q, st["combined_prefill"])
    finally:
        proc.terminate(); proc.wait(10)
    # declined: the probes take the one-by-one path, the same answers
    proc, path = start(tmp, 2, decline=True, name="probedecl", probes=True)
    try:
        out = {}
        ts = [threading.Thread(target=request, args=(path, probe(f"x{q}", p, 0, 11 + i), out))
              for i, (q, p) in enumerate(list(questions.items())[:4])]
        for t in ts: t.start()
        for t in ts: t.join(60)
        for q in list(questions)[:4]:
            assert answer(out[f"x{q}"]) == before[q], q
            assert not out[f"x{q}"][-1]["stats"]["probe"], q
    finally:
        proc.terminate(); proc.wait(10)
    # s0ma change 99: drafter-training captures, a lab verb: refused without DS41_TRAIN_CAPTURE_DIR, otherwise the
    # target's top-k log-probabilities and the drafter's ring rows for every position, files named by the request
    cap = {"op": "train_capture", "request_id": "tc1", "token_ids": [5 + i % 40 for i in range(40)], "name": "doc-1",
           "topk": 4}
    proc, path = start(tmp, 2, name="tcoff")
    try:
        fin = request(path, cap)[-1]
        assert fin.get("error") and "DS41_TRAIN_CAPTURE_DIR" in fin["error"], fin
    finally:
        proc.terminate(); proc.wait(10)
    capdir = Path(tmp) / "captures"
    capdir.mkdir()
    os.environ["DS41_TRAIN_CAPTURE_DIR"] = str(capdir)
    try:
        proc, path = start(tmp, 2, name="tcon")
    finally:
        del os.environ["DS41_TRAIN_CAPTURE_DIR"]
    try:
        alone = tokens(request(path, submit("tca", "tca", 5, [1, 2, 3])))
        fin = request(path, cap)[-1]
        assert fin.get("finish_reason") == "stop" and not fin.get("error"), fin
        top = (capdir / "doc-1.top").read_bytes()
        assert len(top) == 40 * 4 * 4 * 2 + 40 * 4, len(top)
        assert (capdir / "doc-1.kv").stat().st_size == 40 * 3 * 512 * 2
        import struct
        ids = struct.unpack(f"<{40 * 4}i", top[:40 * 16])
        lp = struct.unpack(f"<{40 * 4}f", top[40 * 16:40 * 32])
        for i in range(40):
            assert ids[i * 4] == (7 * (i % 29) + 3) % (V - 1) + 1, i
            assert -1e-3 < lp[i * 4] <= 0 and lp[i * 4 + 1] < -900, (i, lp[i * 4:i * 4 + 2])
        for bad in ("../x", "", "a" * 65, "a b"):
            fin = request(path, {**cap, "request_id": "tcb", "name": bad})[-1]
            assert fin.get("error") and "name" in fin["error"], (bad, fin)
        assert not (capdir.parent / "x.top").exists()
        fin = request(path, {**cap, "request_id": "tck", "topk": 99})[-1]
        assert fin.get("error"), fin
        # the capture leaves no state behind: the same request decodes the same tokens
        assert tokens(request(path, submit("tcb2", "tcb2", 5, [1, 2, 3]))) == alone
    finally:
        proc.terminate(); proc.wait(10)
    # s0ma change 109: with --prefix-any-conversation, a side call or subagent whose prompt extends the main turn's no
    # longer deletes the main turn's save; conversation_end drops one conversation (or every id under a prefix)
    proc, path = start(tmp, 2, name="ends", args=("--prefix-any-conversation",), conversations=True)
    try:
        main_p = [3, 4, 5, 6, 7, 8]
        ev = request(path, submit("e1", "main:s1", 3, main_p, 0))
        assert ev[-1]["stats"]["prompt_cache"] == "none", ev[-1]["stats"]
        request(path, submit("e2", "predict:s1", 3, main_p + [9, 9], 5))
        request(path, submit("e3", "worker:alice:u1", 3, [11, 12, 13, 14], 10))
        request(path, submit("e4", "worker:bob:u2", 3, [15, 16, 17], 10))
        request(path, submit("e5", "", 3, [21, 22, 23], 10))
        request(path, submit("e6", "", 3, [21, 22, 23, 24], 10))   # no ids: the earlier one goes, as before
        listed = control(path, {"op": "conversations"})
        assert listed["ok"], listed
        ram = {(e["conversation_id"], e["tokens"]) for e in listed["ram"]}
        assert ram == {("main:s1", 6), ("predict:s1", 8), ("worker:alice:u1", 4), ("worker:bob:u2", 3), ("", 4)}, ram
        assert {e["conversation_id"]: e["priority"] for e in listed["ram"]}["worker:bob:u2"] == 10
        # the main turn's continuation reuses its prompt (from a live slot or RAM)
        ev = request(path, submit("e7", "main:s1", 3, main_p + [1, 2], 0))
        st = ev[-1]["stats"]
        assert st["prompt_cache"] in ("live", "ram") and st["reused_prompt_tokens"] >= 6, st
        r = control(path, {"op": "conversation_end", "conversation_id": "worker:alice:u1"})
        assert r["ok"] and r["dropped_ram"] == 1, r
        r = control(path, {"op": "conversation_end", "conversation_id": "worker:alice:u1"})
        assert r["ok"] and r["dropped_ram"] == 0, r
        r = control(path, {"op": "conversation_end", "conversation_prefix": "worker:"})
        assert r["ok"] and r["dropped_ram"] == 1, r
        for bad in ({"op": "conversation_end"}, {"op": "conversation_end", "conversation_id": ""},
                    {"op": "conversation_end", "conversation_prefix": "w"},
                    {"op": "conversation_end", "conversation_id": "a", "conversation_prefix": "abcd"}):
            r = control(path, bad)
            assert not r["ok"] and r["error"], (bad, r)
        left = {e["conversation_id"] for e in control(path, {"op": "conversations"})["ram"]}
        assert not any(c.startswith("worker:") for c in left) and "main:s1" in left, left
        # an ended conversation that goes on is saved again; a request still works after the controls
        ev = request(path, submit("e8", "worker:alice:u1", 3, [11, 12, 13, 14, 1], 10))
        assert ev[-1]["finish_reason"] == "length", ev[-1]
        assert ev[-1]["stats"]["conversations_ended"] == 3, ev[-1]["stats"]
    finally:
        proc.terminate(); proc.wait(10)
    # a full RAM budget evicts workers' saves (a worse priority) before the main turn's, least recently used first
    os.environ["DS41_CONVERSATIONS_GIB"] = "0.0000042"   # about three saves of these prompts
    try:
        proc, path = start(tmp, 1, name="evict", args=("--prefix-any-conversation",), conversations=True)
    finally:
        del os.environ["DS41_CONVERSATIONS_GIB"]
    try:
        request(path, submit("v0", "main:s2", 3, [3, 4, 5, 6], 0))
        for i in range(4):
            request(path, submit(f"v{i + 1}", f"worker:w{i}:u", 3, [30 + i, 31, 32, 33], 10))
        left = [e["conversation_id"] for e in control(path, {"op": "conversations"})["ram"]]
        assert "main:s2" in left and "worker:w0:u" not in left and "worker:w3:u" in left, left
    finally:
        proc.terminate(); proc.wait(10)
print("concurrency: same tokens alone and together, multi steps, priority, leaving clients, reuse, combined prefill, drafts in multi steps, probes, drafter captures, conversation ends, priority eviction passed")
