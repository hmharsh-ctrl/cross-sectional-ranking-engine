"""
Day 10: digital-compliance toolkit  (used by agent_pipeline.py)

  * append_audit / verify_chain  : tamper-evident hash-chain audit log (each record contains the hash of the previous one)
  * emit_lineage                 : OpenLineage-style events linking every output file (SHA-256) to its input files
  * pii_scan_df                  : blocks personal data (PAN, Aadhaar, mobile, e-mail, suspicious column names)
  * build_model_card / card_complete / card_to_markdown : governance document; deployment is blocked if incomplete
"""
import hashlib, json, re, subprocess
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

AUDIT_PATH = Path("audit/agent_audit.jsonl")
LINEAGE_PATH = Path("lineage/lineage_events.jsonl")


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, default=str, sort_keys=True).encode()).hexdigest()


def sha256_file(p, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------- hash-chain audit log ----------------
def _last(path: Path):
    if not path.exists():
        return "GENESIS", 0
    last = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last = line
    if last is None:
        return "GENESIS", 0
    r = json.loads(last)
    return r["hash"], r["seq"]


def append_audit(agent, tool, args, result, status="call", path: Path = AUDIT_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    prev, seq = _last(path)
    rec = {"seq": seq + 1, "ts": utcnow(), "status": status, "agent": agent, "tool": tool,
           "args": args, "result_hash": sha256_obj(result), "prev": prev}
    rec["hash"] = sha256_obj(rec)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str, sort_keys=True) + "\n")
    return rec


def verify_chain(path: Path = AUDIT_PATH):
    """Returns (ok, n_records, first_bad_line or None). Any edit, deletion or re-ordering breaks the chain."""
    if not path.exists():
        return False, 0, "missing"
    prev, n = "GENESIS", 0
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line); h = rec.pop("hash", None)
            if rec.get("prev") != prev or sha256_obj(rec) != h or rec.get("seq") != n + 1:
                return False, n, i
            prev, n = h, n + 1
    return True, n, None


# ---------------- lineage ----------------
def fingerprint(p) -> dict:
    p = Path(p)
    return {"path": str(p).replace("\\", "/"), "sha256": sha256_file(p), "bytes": p.stat().st_size}


def emit_lineage(job, inputs, outputs, run_id, path: Path = LINEAGE_PATH, facets=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    ev = {"eventType": "COMPLETE", "eventTime": utcnow(), "run": {"runId": run_id},
          "job": {"namespace": "alpha_foundry", "name": job},
          "inputs": [fingerprint(p) for p in inputs if Path(p).exists()],
          "outputs": [fingerprint(p) for p in outputs if Path(p).exists()], "facets": facets or {}}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, sort_keys=True) + "\n")
    return ev


def lineage_events(run_id, path: Path = LINEAGE_PATH):
    if not path.exists():
        return []
    return [e for e in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip()) if e["run"]["runId"] == run_id]


# ---------------- PII scan ----------------
PII_COLS = re.compile(r"(e-?mail|phone|mobile|aadhaar|aadhar|pan_?no|passport|address|dob|birth|account_?no|ifsc|holder_?name|customer)", re.I)
PII_PATTERNS = {"email": r"[\w.+-]+@[\w-]+\.[\w.-]+", "pan": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
                "aadhaar": r"\b\d{4}\s?\d{4}\s?\d{4}\b", "mobile_in": r"\b[6-9]\d{9}\b"}


def pii_scan_df(df: pd.DataFrame, name: str, max_cells=50000) -> dict:
    findings = []
    for c in df.columns:
        if PII_COLS.search(str(c)):
            findings.append({"table": name, "column": str(c), "type": "suspicious_column_name"})
    for c in df.select_dtypes(exclude=["number", "bool", "datetime"]).columns:      # every text-like column, any pandas version
        s = df[c].dropna().astype(str).head(max_cells)
        for k, rx in PII_PATTERNS.items():
            n = int(s.str.contains(rx, regex=True).sum())
            if n:
                findings.append({"table": name, "column": str(c), "type": k, "matches": n})
    return {"table": name, "rows_scanned": int(len(df)), "clean": not findings, "findings": findings}


# ---------------- model card ----------------
REQUIRED_CARD_KEYS = ["model_id", "created", "intended_use", "universe", "train_period", "label", "features", "cv",
                      "ensemble", "champion_challenger", "oos_metrics", "live_metrics", "calibration",
                      "known_limitations", "approved_by", "approved_on", "code_commit", "data_snapshot"]


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "no-git-repo"


def card_complete(card: dict):
    missing = [k for k in REQUIRED_CARD_KEYS if card.get(k) in (None, "", [], {})]
    return (not missing), missing


def card_to_markdown(card: dict) -> str:
    lines = [f"# Model card: {card['model_id']}", ""]
    for k, v in card.items():
        if k == "model_id":
            continue
        lines.append(f"## {k.replace('_', ' ').title()}")
        if isinstance(v, (list, tuple)):
            lines += [f"- {x}" for x in v]
        elif isinstance(v, dict):
            lines += [f"- **{a}**: {b}" for a, b in v.items()]
        else:
            lines.append(str(v))
        lines.append("")
    return "\n".join(lines)