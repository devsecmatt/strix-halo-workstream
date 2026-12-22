#!/usr/bin/env python3
"""
llm-dashboard — lightweight system + llama.cpp router dashboard.

Single-file, stdlib only. Serves a dark-themed dashboard on 127.0.0.1:8090
(JSON API at /api/snapshot). Collects:

  * CPU / load / RAM / swap / temps   from /proc and hwmon
  * GPU busy + GTT                    from amdgpu sysfs
  * Network rates                     from /proc/net/dev deltas
  * Disks                             from /proc/mounts + statvfs
  * Router model status/ports         from http://127.0.0.1:8080/v1/models
  * Loaded-since                      from backend process start time
  * Token I/O per model (all time)    by parsing `docker logs llm-router`
    incrementally ("prompt eval time = … / N tokens" and "eval time = …").
    Cumulative totals live in a small SQLite DB so they survive container
    recreation; attribution port->model comes from the log itself
    ("loading model '<path>'") mapped through models.ini.

Env overrides: DASH_PORT, DASH_ROUTER, DASH_CONTAINER, DASH_INI, DASH_DB
"""

import configparser
import glob
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("DASH_PORT", "8090"))
ROUTER = os.environ.get("DASH_ROUTER", "http://127.0.0.1:8080")
CONTAINER = os.environ.get("DASH_CONTAINER", "llm-router")
INI_PATH = os.environ.get("DASH_INI", os.path.expanduser("~/llm-router/models.ini"))
DB_PATH = os.environ.get(
    "DASH_DB",
    os.path.expanduser("~/.local/share/llm-dashboard/llm-dashboard.db"),
)
HISTORY = 150  # samples kept per sparkline (~5 min at 2 s)

LOCK = threading.Lock()
STATE = {}          # latest snapshot values
RING = {}           # name -> deque[(t, value)]

# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def read_file(path):
    try:
        with open(path, "r") as f:
            return f.read()
    except OSError:
        return None


def btime():
    m = re.search(r"^btime (\d+)", read_file("/proc/stat") or "", re.M)
    return int(m.group(1)) if m else 0


BTIME = btime()
HZ = os.sysconf("SC_CLK_TCK")


def ring(name):
    if name not in RING:
        RING[name] = deque(maxlen=HISTORY)
    return RING[name]


# --------------------------------------------------------------------------
# system collectors
# --------------------------------------------------------------------------

CPU_PREFIX_EXCLUDE = ("lo", "veth", "docker", "br-", "virbr", "tap", "tun", "kube")


def sample_cpu(prev):
    data = read_file("/proc/stat")
    if not data:
        return prev, None
    parts = data.splitlines()[0].split()[1:]
    vals = [int(x) for x in parts]
    total = sum(vals)
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    out = None
    if prev:
        dt = total - prev[0]
        di = idle - prev[1]
        if dt > 0:
            out = round(100.0 * (dt - di) / dt, 1)
    la = read_file("/proc/loadavg")
    load = [float(x) for x in la.split()[:3]] if la else [0, 0, 0]
    return (total, idle), {"pct": out, "cores": os.cpu_count(), "load": load}


def sample_mem():
    mi = {}
    data = read_file("/proc/meminfo")
    if not data:
        return None
    for line in data.splitlines():
        k, _, v = line.partition(":")
        mi[k] = int(v.split()[0]) * 1024  # kB -> bytes
    total = mi.get("MemTotal", 0)
    avail = mi.get("MemAvailable", 0)
    return {
        "total": total,
        "used": total - avail,
        "avail": avail,
        "pct": round(100.0 * (total - avail) / total, 1) if total else 0,
        "swap_total": mi.get("SwapTotal", 0),
        "swap_used": mi.get("SwapTotal", 0) - mi.get("SwapFree", 0),
        "buffers_cache": mi.get("Buffers", 0) + mi.get("Cached", 0),
    }


def sample_gpu():
    gpus = []
    for busy_path in sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")):
        dev = os.path.dirname(busy_path)
        try:
            busy = int(read_file(busy_path).strip())
        except (TypeError, ValueError):
            continue

        def mem(field):
            p = os.path.join(dev, field)
            try:
                return int(read_file(p).strip())
            except (TypeError, ValueError):
                return 0

        gpus.append({
            "name": os.path.basename(os.path.dirname(dev)),  # cardN
            "busy": busy,
            "gtt_total": mem("mem_info_gtt_total"),
            "gtt_used": mem("mem_info_gtt_used"),
        })
    return gpus


def sample_temps():
    """Best-effort CPU + GPU temperatures from hwmon."""
    out = {}
    for hp in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name = (read_file(os.path.join(hp, "name")) or "").strip()
        for lp in glob.glob(os.path.join(hp, "temp*_label")):
            idx = os.path.basename(lp)[4:-6]
            label = (read_file(lp) or "").strip()
            raw = read_file(os.path.join(hp, f"temp{idx}_input"))
            try:
                val = int(raw) / 1000.0
            except (TypeError, ValueError):
                continue
            if name == "k10temp" and label == "Tctl":
                out["cpu"] = round(val, 1)
            elif name == "amdgpu" and label in ("junction", "edge") and label not in out:
                out["gpu"] = round(val, 1)
    return out


def sample_net(prev):
    data = read_file("/proc/net/dev")
    if not data:
        return prev, None
    cur = {}
    for line in data.splitlines()[2:]:
        name, _, rest = line.partition(":")
        name = name.strip()
        if not name or name.startswith(CPU_PREFIX_EXCLUDE):
            continue
        f = rest.split()
        cur[name] = (int(f[0]), int(f[8]))  # rx bytes, tx bytes
    out = None
    if prev:
        rx = tx = 0
        per = {}
        for name, (r, t) in cur.items():
            if name in prev:
                dr = max(0, r - prev[name][0])
                dt = max(0, t - prev[name][1])
            else:
                dr = dt = 0
            rx += dr
            tx += dt
            per[name] = {"rx": dr, "tx": dt}
        out = {"rx": rx, "tx": tx, "per": per}
    return cur, out


def sample_disk():
    seen = set()
    disks = []
    data = read_file("/proc/mounts")
    if not data:
        return disks
    pseudo = ("proc", "sysfs", "devtmpfs", "tmpfs", "cgroup", "overlay", "squashfs",
              "fuse", "ramfs", "devpts", "securityfs", "pstore", "efivarfs", "bpf",
              "tracefs", "debugfs", "mqueue", "hugetlbfs", "binfmt", "autofs",
              "configfs", "fuse.portal", "nsfs", "network", "none")
    for line in data.splitlines():
        f = line.split()
        if len(f) < 3:
            continue
        dev, mnt, fstype = f[0], f[1], f[2]
        if any(fstype.startswith(p) for p in pseudo) or dev.startswith("overlay"):
            continue
        try:
            st = os.statvfs(mnt)
        except OSError:
            continue
        total = st.f_blocks * st.f_frsize
        if total == 0 or dev in seen:
            continue
        seen.add(dev)
        free = st.f_bavail * st.f_frsize
        disks.append({
            "device": dev, "mount": mnt, "fstype": fstype,
            "total": total, "free": free, "used": total - free,
            "pct": round(100.0 * (total - free) / total, 1),
        })
    disks.sort(key=lambda d: (d["mount"] != "/", d["mount"]))
    return disks


# --------------------------------------------------------------------------
# models.ini + router
# --------------------------------------------------------------------------

def load_ini_presets():
    """alias -> {path, ctx, sleep_s}"""
    presets = {}
    cp = configparser.RawConfigParser()
    try:
        with open(INI_PATH) as f:
            # models.ini starts with a global 'version = 1' line (no section
            # header), which configparser rejects; wrap it in a throwaway
            # section so global options don't kill the whole parse.
            cp.read_string("[__root__]\n" + f.read())
    except Exception:
        return presets
    for alias in cp.sections():
        if alias == "__root__":
            continue
        path = cp[alias].get("model", "").strip()
        presets[alias] = {
            "path": path,
            "ctx": cp[alias].get("ctx-size", "?"),
            "sleep_s": int(cp[alias].get("sleep-idle-seconds", "0") or 0),
        }
    return presets


PRESETS = load_ini_presets()
PATH_TO_ALIAS = {p["path"]: a for a, p in PRESETS.items() if p["path"]}


def backend_pid_start(port, alias):
    """Find the host PID of the llama-server backend for port/alias; return start epoch."""
    for pdir in glob.glob("/proc/[0-9]*/cmdline"):
        raw = read_file_bytes(pdir)
        if not raw or b"llama-server" not in raw:
            continue
        args = raw.split(b"\0")
        def flag(name):
            try:
                i = args.index(name.encode())
                return args[i + 1].decode(errors="replace")
            except (ValueError, IndexError):
                return None
        if flag("--port") == str(port) or flag("--alias") == alias:
            if flag("--alias") in (alias, None) or flag("--port") == str(port):
                try:
                    stat = read_file(os.path.dirname(pdir) + "/stat")
                    fields = stat.rsplit(")", 1)[1].split()
                    return BTIME + int(fields[19]) / HZ, int(os.path.basename(pdir))
                except (TypeError, ValueError, IndexError):
                    return None, None
    return None, None


def read_file_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def poll_router():
    """Fetch /v1/models; return {models:[...]} for the snapshot."""
    out = {"ok": False, "models": []}
    try:
        req = urllib.request.Request(ROUTER + "/v1/models",
                                     headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.load(resp)
    except Exception as e:
        out["error"] = str(e)
        return out
    out["ok"] = True
    for m in data.get("data", []):
        status = (m.get("status") or {}).get("value", "?")
        args = (m.get("status") or {}).get("args") or []
        entry = {"id": m["id"], "status": status}
        preset = PRESETS.get(m["id"], {})
        entry["ctx"] = preset.get("ctx", "?")
        entry["sleep_s"] = preset.get("sleep_s", 0)
        port = None
        if "--port" in args:
            i = args.index("--port")
            if i + 1 < len(args):
                port = args[i + 1]
        if status == "loaded" and port and port != "0":
            entry["port"] = port
            with LOCK:
                portmap = dict(STATE.get("portmap", {}))
            portmap[port] = m["id"]
            with LOCK:
                STATE["portmap"] = portmap
            started, pid = backend_pid_start(port, m["id"])
            if started:
                entry["loaded_seconds"] = int(time.time() - started)
                entry["pid"] = pid
        out["models"].append(entry)
    return out


# --------------------------------------------------------------------------
# token accounting (docker logs parsing)
# --------------------------------------------------------------------------

RE_LINE = re.compile(r"^(?P<ts>\d{4}-\d{2}-\d{2}T[\d:.]+Z)\s+(?P<rest>.*)$")
RE_PORT = re.compile(r"^\[(\d+)\]")
RE_LOAD = re.compile(r"load_model: loading model '([^']+)'")
RE_PROMPT = re.compile(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
RE_EVAL = re.compile(r"(?<!prompt )eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
RE_NGEN = re.compile(r"n_gen =\s+(\d+), tg =\s+([\d.]+) t/s")


class TokenStore:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS tokens(
                model TEXT PRIMARY KEY, prompt INTEGER, completion INTEGER,
                requests INTEGER, gen_ms REAL, prompt_ms REAL,
                first_ts TEXT, last_ts TEXT);
            CREATE TABLE IF NOT EXISTS daily(
                model TEXT, day TEXT, prompt INTEGER, completion INTEGER,
                PRIMARY KEY(model, day));
        """)
        self.db.commit()
        self.lock = threading.Lock()
        self.totals = {}     # model -> dict
        self.sessions = {}   # port -> {"model":…, "prompt":…, "completion":…}
        for row in self.db.execute("SELECT * FROM tokens"):
            self.totals[row[0]] = dict(
                model=row[0], prompt=row[1], completion=row[2], requests=row[3],
                gen_ms=row[4], prompt_ms=row[5], first_ts=row[6], last_ts=row[7])

    def last_ts(self):
        cur = self.db.execute("SELECT value FROM meta WHERE key='last_ts'")
        row = cur.fetchone()
        return row[0] if row else None

    def add(self, model, ts, kind, ms, n):
        t = self.totals.get(model)
        day = ts[:10]
        if t is None:
            t = dict(model=model, prompt=0, completion=0, requests=0,
                     gen_ms=0.0, prompt_ms=0.0, first_ts=ts, last_ts=ts)
            self.totals[model] = t
        if kind == "prompt":
            t["prompt"] += n
            t["prompt_ms"] += ms
        else:
            t["completion"] += n
            t["gen_ms"] += ms
            t["requests"] += 1
        t["first_ts"] = min(t["first_ts"], ts)
        t["last_ts"] = max(t["last_ts"], ts)
        p_n = n if kind == "prompt" else 0
        c_n = 0 if kind == "prompt" else n
        self.db.execute(
            "INSERT INTO daily(model,day,prompt,completion) VALUES(?,?,?,?) "
            "ON CONFLICT(model,day) DO UPDATE SET prompt=prompt+excluded.prompt,"
            " completion=completion+excluded.completion",
            (model, day, p_n, c_n))
        self.db.execute(
            "INSERT INTO tokens VALUES(?,?,?,?,?,?,?,?) "
            "ON CONFLICT(model) DO UPDATE SET prompt=prompt+excluded.prompt,"
            " completion=completion+excluded.completion,"
            " requests=requests+excluded.requests,"
            " gen_ms=gen_ms+excluded.gen_ms,"
            " prompt_ms=prompt_ms+excluded.prompt_ms,"
            " first_ts=MIN(first_ts,excluded.first_ts),"
            " last_ts=MAX(last_ts,excluded.last_ts)",
            (model, n if kind == "prompt" else 0, 0 if kind == "prompt" else n,
             0 if kind == "prompt" else 1, ms if kind == "eval" else 0.0,
             ms if kind == "prompt" else 0.0, ts, ts))

    def commit(self):
        self.db.commit()


STORE = TokenStore(DB_PATH)


def docker_logs(since):
    cmd = ["docker", "logs", "--timestamps"]
    if since:
        cmd += ["--since", since]
    cmd.append(CONTAINER)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return proc.stdout


def resolve_model(port, portmap, path):
    if path:
        alias = PATH_TO_ALIAS.get(path)
        # fall back: match repo-dir token to alias crudely
        if alias is None:
            for a in PRESETS:
                if a.replace("-", "").replace(".", "") in path.replace("-", "").replace(".", "").lower():
                    alias = a
                    break
        portmap[port] = alias
        return alias
    return portmap.get(port)


def process_lines(text, state):
    """Parse one batch of log lines. state: {portmap, first, last_ts, live}"""
    portmap = state["portmap"]
    changed = False
    for line in text.splitlines():
        m = RE_LINE.match(line)
        if not m:
            continue
        ts, rest = m.group("ts"), m.group("rest")
        pm = RE_PORT.match(rest)
        port = pm.group(1) if pm else None
        body = rest[pm.end():] if pm else rest

        lm = RE_LOAD.search(body)
        if lm and port:
            alias = resolve_model(port, portmap, lm.group(1))
            with STORE.lock:
                STORE.sessions[port] = {"model": alias or f"port-{port}",
                                        "prompt": 0, "completion": 0}
            changed = True
            continue
        if "srv  server_run_i: model loaded" in body and port:
            with STORE.lock:
                sess = STORE.sessions.setdefault(
                    port, {"model": portmap.get(port) or f"port-{port}",
                           "prompt": 0, "completion": 0})
                sess["prompt"] = 0
                sess["completion"] = 0
            continue

        em = RE_PROMPT.search(body)
        kind = None
        if em:
            kind, ms, n = "prompt", float(em.group(1)), int(em.group(2))
        else:
            em = RE_EVAL.search(body)
            if em:
                kind, ms, n = "eval", float(em.group(1)), int(em.group(2))
        if kind:
            model = resolve_model(port, portmap, None) or "unknown"
            with STORE.lock:
                STORE.add(model, ts, kind, ms, n)
                sess = STORE.sessions.get(port or "")
                if sess:
                    sess[kind if kind == "prompt" else "completion"] += n
            changed = True

        nm = RE_NGEN.search(body)
        if nm:
            state["live"] = {"ts": ts, "port": port, "n_gen": int(nm.group(1)),
                             "tg": float(nm.group(2))}
    state["last_ts"] = ts if text else state.get("last_ts")
    if changed:
        STORE.commit()


def log_thread():
    state = {"portmap": {}, "last_ts": None, "live": None}
    # seed portmap with anything the router currently reports
    with LOCK:
        state["portmap"] = dict(STATE.get("portmap", {}))
    since = STORE.last_ts()          # None on first run -> full history
    first = since is None
    while True:
        try:
            text = docker_logs(since)
            if text:
                with LOCK:
                    state["portmap"].update(STATE.get("portmap", {}))
                    state["portmap"].update({p: s["model"] for p, s in STORE.sessions.items()})
                process_lines(text, state)
                if state["live"]:
                    with LOCK:
                        STATE["live"] = state["live"]
                last = None
                for line in reversed(text.splitlines()):
                    m = RE_LINE.match(line)
                    if m:
                        last = m.group("ts")
                        break
                if last:
                    since = last
                    STORE.db.execute(
                        "INSERT INTO meta(key,value) VALUES('last_ts',?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (last,))
                    STORE.commit()
            if first:
                first = False
        except Exception as e:
            with LOCK:
                STATE["log_error"] = f"{type(e).__name__}: {e}"
        time.sleep(10)


# --------------------------------------------------------------------------
# sampler thread
# --------------------------------------------------------------------------

def sampler_thread():
    prev_cpu = None
    prev_net = None
    t0 = time.time()
    sample_cpu(None)          # prime
    prev_cpu = None
    # re-prime after a tiny delay so the first delta is short
    time.sleep(1)
    prev_cpu = sample_cpu(None)[0]
    sample_net(None)
    while True:
        t0 = time.time()
        prev_cpu, cpu = sample_cpu(prev_cpu)
        mem = sample_mem()
        gpus = sample_gpu()
        temps = sample_temps()
        prev_net, net = sample_net(prev_net)
        disks = sample_disk()
        up = float(read_file("/proc/uptime").split()[0]) if read_file("/proc/uptime") else 0
        ring("cpu").append((t0, cpu["pct"] if cpu and cpu["pct"] is not None else 0))
        ring("mem").append((t0, mem["pct"] if mem else 0))
        ring("gpu").append((t0, gpus[0]["busy"] if gpus else 0))
        ring("rx").append((t0, net["rx"] if net else 0))
        ring("tx").append((t0, net["tx"] if net else 0))
        with LOCK:
            STATE.update(cpu=cpu, mem=mem, gpus=gpus, temps=temps, net=net,
                         disks=disks, uptime=up)
        time.sleep(max(0.0, 2.0 - (time.time() - t0)))


def router_thread():
    while True:
        info = poll_router()
        with LOCK:
            STATE["router"] = info
        time.sleep(5)


# --------------------------------------------------------------------------
# snapshot + HTTP
# --------------------------------------------------------------------------

def snapshot():
    with LOCK:
        router = dict(STATE.get("router") or {"ok": False, "models": []})
        live = None
        raw_live = None
        # live generation comes from the log thread's last write
        raw_live = STATE.get("live")
        portmap = dict(STATE.get("portmap", {}))
        snap = {
            "time": time.time(),
            "host": os.uname().nodename,
            "uptime": STATE.get("uptime", 0),
            "cpu": STATE.get("cpu"),
            "mem": STATE.get("mem"),
            "gpus": STATE.get("gpus", []),
            "temps": STATE.get("temps", {}),
            "net": STATE.get("net"),
            "disks": STATE.get("disks", []),
            "router": router,
            "log_error": STATE.get("log_error"),
            "spark": {k: [round(v, 1) for (_, v) in RING.get(k, [])] for k in RING},
            "tokens": {},
            "sessions": {},
        }
    with STORE.lock:
        models = []
        for t in STORE.totals.values():
            avg = round(t["completion"] / (t["gen_ms"] / 1000.0), 1) if t["gen_ms"] > 0 else None
            models.append({**t, "avg_tps": avg})
        models.sort(key=lambda m: -(m["prompt"] + m["completion"]))
        total = {
            "prompt": sum(m["prompt"] for m in models),
            "completion": sum(m["completion"] for m in models),
            "requests": sum(m["requests"] for m in models),
            "since": min((m["first_ts"] for m in models), default=None),
        }
        snap["tokens"] = {"models": models, "total": total}
        snap["sessions"] = {p: dict(s) for p, s in STORE.sessions.items()}
        days = {}
        for (model, day, p, c) in STORE.db.execute(
                "SELECT model, day, COALESCE(prompt,0), COALESCE(completion,0) FROM daily"):
            d = days.setdefault(day, {})
            d["prompt"] = d.get("prompt", 0) + p
            d["completion"] = d.get("completion", 0) + c
        snap["tokens"]["daily"] = [
            {"day": k, **v} for k, v in sorted(days.items())][-30:]
    # live generation freshness
    if raw_live:
        try:
            ts = time.mktime(time.strptime(raw_live["ts"][:19], "%Y-%m-%dT%H:%M:%S"))
            ts += time.timezone if time.daylight == 0 else time.altzone
            age = time.time() - ts
        except Exception:
            age = 999
        if age < 10:
            model = portmap.get(raw_live["port"])
            snap["live"] = {**raw_live, "model": model, "age": round(age, 1)}
    return snap


HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Strix Halo — LLM Dashboard</title>
<style>
:root{--bg:#0b0e14;--card:#131823;--edge:#1f2735;--tx:#c9d4e3;--dim:#6b7a90;
--acc:#4da3ff;--ok:#3ddc84;--warn:#ffb454;--bad:#ff6b6b;--mono:ui-monospace,SFMono-Regular,Menlo,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);
font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
header{display:flex;justify-content:space-between;align-items:baseline;
padding:14px 20px;border-bottom:1px solid var(--edge)}
h1{font-size:16px;margin:0;font-weight:600}h1 .sub{color:var(--dim);font-weight:400;margin-left:10px}
#clock{color:var(--dim);font-family:var(--mono);font-size:13px}
main{display:grid;gap:12px;padding:16px 20px;max-width:1280px;margin:0 auto;
grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
.card{background:var(--card);border:1px solid var(--edge);border-radius:10px;padding:12px 14px}
.card h2{font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:var(--dim);
margin:0 0 8px;font-weight:600;display:flex;justify-content:space-between}
.big{font-size:26px;font-family:var(--mono);font-weight:600}
.row{display:flex;justify-content:space-between;gap:8px;padding:2px 0}
.row .k{color:var(--dim)} .v{font-family:var(--mono)}
.bar{height:6px;background:#0a0d13;border-radius:3px;overflow:hidden;margin:6px 0 2px}
.bar i{display:block;height:100%;background:var(--acc);border-radius:3px;transition:width .5s}
.bar i.hot{background:var(--bad)} .bar i.warm{background:var(--warn)}
canvas{width:100%;height:38px;display:block;margin-top:6px}
.wide{grid-column:1/-1}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;background:var(--dim)}
.dot.loaded{background:var(--ok);box-shadow:0 0 6px var(--ok)}
.dot.loading{background:var(--warn)}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:13px}
th{color:var(--dim);font-weight:500;text-align:right;padding:4px 8px;font-size:11px;text-transform:uppercase}
td{text-align:right;padding:4px 8px;border-top:1px solid var(--edge)}
th:first-child,td:first-child{text-align:left}
tr.tot td{border-top:2px solid var(--edge);font-weight:600}
.pill{font-size:11px;padding:1px 8px;border-radius:9px;border:1px solid var(--edge);color:var(--dim)}
.gen{color:var(--ok)} .idle{color:var(--dim)}
#err{color:var(--bad);font-size:12px;display:none;padding:0 20px 10px}
a{color:var(--acc)}
</style></head><body>
<header><h1>Strix Halo · LLM Dashboard<span class="sub" id="host"></span></h1>
<span id="clock">—</span></header>
<div id="err"></div>
<main>
 <div class="card"><h2>CPU <span id="cpu-temp"></span></h2>
  <div class="big" id="cpu-pct">—</div>
  <div class="row"><span class="k">load 1/5/15</span><span class="v" id="cpu-load"></span></div>
  <canvas id="spark-cpu"></canvas></div>
 <div class="card"><h2>Memory (unified)</h2>
  <div class="big" id="mem-pct">—</div>
  <div class="bar"><i id="mem-bar"></i></div>
  <div class="row"><span class="k">used / total</span><span class="v" id="mem-abs"></span></div>
  <div class="row"><span class="k">swap</span><span class="v" id="swap"></span></div>
  <canvas id="spark-mem"></canvas></div>
 <div class="card"><h2>GPU <span id="gpu-temp"></span></h2>
  <div class="big" id="gpu-busy">—</div>
  <div class="bar"><i id="gpu-bar"></i></div>
  <div class="row"><span class="k">GTT mapped</span><span class="v" id="gtt"></span></div>
  <canvas id="spark-gpu"></canvas></div>
 <div class="card"><h2>Network</h2>
  <div class="big" style="font-size:20px"><span class="v" id="net-rx">—</span> ↓
  &nbsp; <span class="v" id="net-tx">—</span> ↑</div>
  <div class="row"><span class="k">interfaces</span><span class="v" id="net-if"></span></div>
  <canvas id="spark-net"></canvas></div>
 <div class="card"><h2>Storage</h2><div id="disks"></div></div>
 <div class="card"><h2>Host</h2>
  <div class="row"><span class="k">uptime</span><span class="v" id="host-up"></span></div>
  <div class="row"><span class="k">models preset</span><span class="v" id="n-models"></span></div>
  <div class="row"><span class="k">tokens since</span><span class="v" id="since"></span></div>
  <div class="row"><span class="k">router</span><span class="v" id="router-st"></span></div>
 </div>
 <div class="card wide"><h2>Models <span id="gen-now" class="idle"></span></h2>
  <table id="model-table"></table></div>
 <div class="card wide"><h2>Token I/O — all models, all time
   <span class="pill" id="tok-total"></span></h2>
  <table id="token-table"></table>
  <canvas id="daily-chart" style="height:70px"></canvas></div>
</main>
<script>
const $=id=>document.getElementById(id);
function fmtB(b,d=1){if(b==null)return'—';const u=['B','KB','MB','GB','TB'];let i=0;
 while(b>=1024&&i<4){b/=1024;i++}return b.toFixed(b>=100||i==0?0:d)+' '+u[i]}
function fmtT(n){if(n==null)return'—';if(n>=1e9)return(n/1e9).toFixed(2)+'B';
 if(n>=1e6)return(n/1e6).toFixed(2)+'M';if(n>=1e3)return(n/1e3).toFixed(1)+'k';return''+n}
function fmtDur(s){if(s==null)return'—';const d=Math.floor(s/86400),h=Math.floor(s%86400/3600),
 m=Math.floor(s%3600/60);return(d?d+'d ':'')+(d||h?h+'h ':'')+m+'m'}
function spark(id,data,color){const c=$(id);if(!c)return;const dpr=devicePixelRatio||1;
 const w=c.clientWidth,h=c.clientHeight;if(c.width!=w*dpr){c.width=w*dpr;c.height=h*dpr}
 const x=c.getContext('2d');x.scale(dpr,dpr);x.clearRect(0,0,w,h);
 if(!data||data.length<2)return;const max=Math.max(...data,1);
 x.beginPath();data.forEach((v,i)=>{const px=i/(data.length-1)*w,py=h-2-(v/max)*(h-4);
 i?x.lineTo(px,py):x.moveTo(px,py)});x.strokeStyle=color;x.lineWidth=1.5;x.stroke();
 x.lineTo(w,h);x.lineTo(0,h);x.closePath();x.fillStyle=color+'22';x.fill();
 x.setTransform(1,0,0,1,0,0)}
function barColor(p){return p>90?'hot':p>75?'warm':''}
async function tick(){
 try{
  const r=await fetch('api/snapshot',{cache:'no-store'});const s=await r.json();
  $('err').style.display='none';
  $('host').textContent=s.host+' · '+s.cpu?.cores+' cores';
  $('clock').textContent=new Date(s.time*1000).toLocaleTimeString();
  $('host-up').textContent=fmtDur(s.uptime);
  if(s.cpu){$('cpu-pct').textContent=(s.cpu.pct??0).toFixed(1)+' %';
   $('cpu-load').textContent=s.cpu.load.join(' / ')}
  $('cpu-temp').textContent=s.temps?.cpu!=null?s.temps.cpu+'°C':'';
  if(s.mem){$('mem-pct').textContent=s.mem.pct.toFixed(1)+' %';
   const b=$('mem-bar');b.style.width=s.mem.pct+'%';b.className=barColor(s.mem.pct);
   $('mem-abs').textContent=fmtB(s.mem.used)+' / '+fmtB(s.mem.total);
   $('swap').textContent=fmtB(s.mem.swap_used)+' / '+fmtB(s.mem.swap_total)}
  const g=s.gpus?.[0];
  if(g){$('gpu-busy').textContent=g.busy+' %';const b=$('gpu-bar');
   b.style.width=g.busy+'%';b.className=barColor(g.busy);
   $('gtt').textContent=fmtB(g.gtt_used)+' / '+fmtB(g.gtt_total)}
  $('gpu-temp').textContent=s.temps?.gpu!=null?s.temps.gpu+'°C':'';
  if(s.net){$('net-rx').textContent=fmtB(s.net.rx)+'/s';
   $('net-tx').textContent=fmtB(s.net.tx)+'/s';
   $('net-if').textContent=Object.entries(s.net.per).filter(([k,v])=>v.rx||v.tx)
     .map(([k,v])=>k+' '+fmtB(v.rx)+'/s').slice(0,2).join(', ')||'idle'}
  $('disks').innerHTML=(s.disks||[]).map(d=>
   `<div class="row"><span class="k">${d.mount} <span style="font-size:10px">${d.fstype}</span></span>
    <span class="v">${fmtB(d.used)} / ${fmtB(d.total)} (${d.pct}%)</span></div>
    <div class="bar"><i style="width:${d.pct}%" class="${barColor(d.pct)}"></i></div>`).join('');
  $('router-st').textContent=s.router?.ok?'ok ('+ROUTER+')':'DOWN';
  $('router-st').style.color=s.router?.ok?'var(--ok)':'var(--bad)';
  const models=s.router?.models||[];
  $('n-models').textContent=models.length;
  const loaded=models.filter(m=>m.status==='loaded');
  $('model-table').innerHTML='<tr><th>model</th><th>status</th><th>ctx</th>'+
   '<th>idle sleep</th><th>loaded for</th><th>session in / out</th><th>live</th></tr>'+
   models.map(m=>{
    const sess=s.sessions&&m.port?s.sessions[m.port]:null;
    const isGen=s.live&&s.live.port===m.port;
    return `<tr><td><span class="dot ${m.status}"></span>${m.id}</td>
     <td>${m.status}</td><td>${fmtT(m.ctx*1||null)}</td>
     <td>${m.sleep_s?fmtDur(m.sleep_s):'—'}</td>
     <td>${m.loaded_seconds!=null?fmtDur(m.loaded_seconds):'—'}</td>
     <td>${sess?fmtT(sess.prompt)+' / '+fmtT(sess.completion):'—'}</td>
     <td class="${isGen?'gen':'idle'}">${isGen?s.live.tg.toFixed(1)+' t/s · '+fmtT(s.live.n_gen):''}</td></tr>`
   }).join('');
  const gn=$('gen-now');
  if(s.live){gn.textContent='generating '+s.live.tg.toFixed(1)+' t/s ('+(s.live.model||'')+')';
   gn.className='gen'}else{gn.textContent='idle';gn.className='idle'}
  const tm=s.tokens?.models||[],tt=s.tokens?.total||{};
  $('tok-total').textContent=fmtT(tt.prompt)+' in · '+fmtT(tt.completion)+' out · '+
   (tt.requests!=null?tt.requests.toLocaleString()+' req':'');
  $('since').textContent=tt.since?new Date(tt.since).toLocaleDateString():'—';
  $('token-table').innerHTML='<tr><th>model</th><th>in</th><th>out</th><th>total</th>'+
   '<th>req</th><th>avg t/s</th><th>last seen</th></tr>'+
   tm.map(m=>`<tr><td>${m.model}</td><td>${fmtT(m.prompt)}</td><td>${fmtT(m.completion)}</td>
    <td>${fmtT(m.prompt+m.completion)}</td><td>${m.requests.toLocaleString()}</td>
    <td>${m.avg_tps??'—'}</td><td style="color:var(--dim)">${
     m.last_ts?new Date(m.last_ts).toLocaleString(undefined,{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}):'—'}</td></tr>`).join('')+
   `<tr class="tot"><td>All time</td><td>${fmtT(tt.prompt)}</td><td>${fmtT(tt.completion)}</td>
    <td>${fmtT((tt.prompt||0)+(tt.completion||0))}</td><td>${(tt.requests||0).toLocaleString()}</td><td></td><td></td></tr>`;
  spark('spark-cpu',s.spark.cpu,'#4da3ff');
  spark('spark-mem',s.spark.mem,'#b48cff');
  spark('spark-gpu',s.spark.gpu,'#3ddc84');
  const c=$('spark-net');if(c){const dpr=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;
   if(c.width!=w*dpr){c.width=w*dpr;c.height=h*dpr}const x=c.getContext('2d');x.scale(dpr,dpr);
   x.clearRect(0,0,w,h);const rx=s.spark.rx||[],tx=s.spark.tx||[];
   const max=Math.max(...rx,...tx,1);
   [[rx,'#4da3ff'],[tx,'#ffb454']].forEach(([d,col])=>{if(d.length<2)return;
    x.beginPath();d.forEach((v,i)=>{const px=i/(d.length-1)*w,py=h-2-(v/max)*(h-4);
    i?x.lineTo(px,py):x.moveTo(px,py)});x.strokeStyle=col;x.lineWidth=1.5;x.stroke()});
   x.setTransform(1,0,0,1,0,0)}
  dailyChart(s.tokens?.daily||[]);
 }catch(e){$('err').style.display='block';$('err').textContent='dashboard error: '+e}
}
function dailyChart(d){const c=$('daily-chart');if(!c)return;const dpr=devicePixelRatio||1;
 const w=c.clientWidth,h=c.clientHeight;if(c.width!=w*dpr){c.width=w*dpr;c.height=h*dpr}
 const x=c.getContext('2d');x.scale(dpr,dpr);x.clearRect(0,0,w,h);
 if(!d.length)return;const max=Math.max(...d.map(v=>v.prompt+v.completion),1);
 const bw=Math.min(18,w/d.length-2);
 d.forEach((v,i)=>{const px=i/d.length*w+1;
  const ch=v.completion/max*(h-14),ph=v.prompt/max*(h-14);
  x.fillStyle='#4da3ff';x.fillRect(px,h-12-ph,bw,ph);
  x.fillStyle='#3ddc84';x.fillRect(px,h-12-ph-ch,bw,ch);
  if(d.length<=15||i%7==0){x.fillStyle='#6b7a90';x.font='9px sans-serif';
   x.fillText(v.day.slice(5),px,h-2)}});
 x.setTransform(1,0,0,1,0,0)}
const ROUTER='127.0.0.1:8080';tick();setInterval(tick,2000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = HTML.encode()
            ctype = "text/html; charset=utf-8"
        elif path == "/api/snapshot":
            body = json.dumps(snapshot()).encode()
            ctype = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    threading.Thread(target=sampler_thread, daemon=True).start()
    threading.Thread(target=router_thread, daemon=True).start()
    threading.Thread(target=log_thread, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"llm-dashboard listening on http://127.0.0.1:{PORT} (db={DB_PATH})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
