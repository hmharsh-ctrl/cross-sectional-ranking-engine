"""
Days 9-10: agent-style pipeline with a typed tool surface, guardrails, lineage, model card, PII gate and a
tamper-evident audit log.   LOCAL version of the AWS design in infra/ (same steps, same order):

    ingest -> data-quality gate -> PIT features -> PIT gate -> score + calibrate + conformal -> IC report
           -> PII scan -> model card -> lineage check -> audit check -> [human approval] -> publish

Usage (project root; needs feature.py, day4/5/8.py, models/lambdarank.joblib, data/processed/labelled.parquet):
    python agent_pipeline.py run --run-date 2026-06-30 --approve publish_scores --approver "Your Name"
    python agent_pipeline.py reproduce --run-date 2026-06-30      # re-run from raw data, compare SHA-256 of the scores
    python agent_pipeline.py demo-guardrails                       # shows blocked actions + tamper detection
    (omit --run-date to use the latest date in the price file)

Agents are role-scoped (least privilege): an agent may only call the tools it owns. The planner here is a fixed
plan (documented agent-style workflow); `plan()` is the single place an LLM planner could be plugged in.
"""
import argparse, json, re, shutil, sys, time, uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression

import compliance as C
from feature import build_features, check_no_lookahead
from day4 import ic_by_date, ic_summary
from day5 import ece, FIT_END
from day8 import qhat_from, bh_select

LAKE = Path("lake")
MODEL_PATH = Path("models/lambdarank.joblib")
WINDOW, EVAL_WIN, LABEL_H = 504, 252, 21
ALPHA_SET, ALPHA_BH = 0.2, 0.8
TOL = 1e-12


# =====================================================================  tool surface
@dataclass
class Tool:
    name: str
    agent: str                              # owner role (least privilege)
    schema: dict                            # argument schema, validated BEFORE the call
    fn: Callable
    requires: list = field(default_factory=list)      # gates that must already be True
    requires_approval: bool = False         # state-changing -> human approval gate
    cost: int = 1


def validate_args(schema: dict, args: dict):
    errs = []
    for k, spec in schema.items():
        if k not in args:
            if spec.get("required", True):
                errs.append(f"missing argument '{k}'")
            continue
        v = args[k]
        if spec["type"] == "date":
            if not (isinstance(v, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)):
                errs.append(f"'{k}' must be YYYY-MM-DD, got {v!r}")
            else:
                try:
                    pd.Timestamp(v)
                except Exception:
                    errs.append(f"'{k}' is not a valid date: {v!r}")
        elif spec["type"] == "float" and not isinstance(v, (int, float)):
            errs.append(f"'{k}' must be a number")
    errs += [f"unexpected argument '{k}'" for k in args if k not in schema]
    return errs


class Guardrails:
    def __init__(self, tools, approved=(), max_steps=40, budget=60):
        self.tools, self.approved, self.max_steps, self.budget = tools, set(approved), max_steps, budget
        self.steps = 0; self.spent = 0

    def check(self, agent, tool_name, args, state):
        if tool_name not in self.tools:
            return False, f"unknown tool '{tool_name}' (not in the registered tool surface)"
        t = self.tools[tool_name]
        if t.agent != agent:
            return False, f"agent '{agent}' is not permitted to call '{tool_name}' (owner: {t.agent})"
        errs = validate_args(t.schema, args)
        if errs:
            return False, "schema validation failed: " + "; ".join(errs)
        if self.steps >= self.max_steps:
            return False, f"step cap {self.max_steps} reached"
        if self.spent + t.cost > self.budget:
            return False, f"budget cap {self.budget} reached"
        missing = [g for g in t.requires if not state["gates"].get(g)]
        if missing:
            return False, f"gates not passed: {missing}"
        if t.requires_approval and tool_name not in self.approved:
            return False, f"'{tool_name}' is state-changing and has no human approval"
        return True, "ok"


# =====================================================================  helpers
def _paths(state, d):
    L = state["lake"]
    return dict(raw=L / "raw" / f"dt={d}", feat=L / "curated" / "features_pit" / f"dt={d}", scores=L / "scores" / f"dt={d}",
                reports=L / "reports" / f"dt={d}", pub=L / "published" / f"dt={d}")


def _read(path):
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _cutoff_and_window(prices_dates, asof, lab):
    """Last labelled date whose 21-day forward label is ALREADY KNOWN on `asof` (point-in-time)."""
    dates = np.sort(pd.unique(prices_dates)); pos = int(np.searchsorted(dates, np.datetime64(asof), side="right")) - 1
    return dates[max(pos - LABEL_H, 0)]


def _clean(df, cols):
    df = df.replace([np.inf, -np.inf], np.nan)
    return df.dropna(subset=cols)


# =====================================================================  tools
def t_ingest_prices(state, run_date):
    P = _paths(state, run_date)
    prices = _read("data/raw/prices.parquet")
    snap = prices[prices["date"] <= pd.Timestamp(run_date)]
    if snap.empty:
        raise ValueError("no prices on or before run_date")
    P["raw"].mkdir(parents=True, exist_ok=True)
    snap.to_parquet(P["raw"] / "prices.parquet", index=False)
    shutil.copy("data/raw/universe.csv", P["raw"] / "universe.csv")
    state["asof"] = str(snap["date"].max().date())
    state["artifacts"].update(prices=str(P["raw"] / "prices.parquet"), universe=str(P["raw"] / "universe.csv"))
    return dict(rows=int(len(snap)), symbols=int(snap["symbol"].nunique()), asof=state["asof"],
                inputs=["data/raw/prices.parquet", "data/raw/universe.csv"],
                outputs=[str(P["raw"] / "prices.parquet"), str(P["raw"] / "universe.csv")])


def t_dq_checks(state, run_date):
    p = _read(state["artifacts"]["prices"])
    ret = p.sort_values(["symbol", "date"]).groupby("symbol")["close"].pct_change().abs()
    checks = {"non_positive_close": int((p["close"] <= 0).sum()), "duplicate_rows": int(p.duplicated(["date", "symbol"]).sum()),
              "nan_close": int(p["close"].isna().sum()), "n_symbols": int(p["symbol"].nunique()),
              "stale_days": int((pd.Timestamp(run_date) - p["date"].max()).days), "jumps_over_50pct": int((ret > 0.5).sum())}
    reasons = [k for k, bad in [("non_positive_close", checks["non_positive_close"] > 0),
                                ("duplicate_rows", checks["duplicate_rows"] > 0), ("nan_close", checks["nan_close"] > 0),
                                ("too_few_symbols", checks["n_symbols"] < 50), ("stale_data", checks["stale_days"] > 5)] if bad]
    state["gates"]["dq_ok"] = not reasons
    return dict(passed=not reasons, failed_checks=reasons, checks=checks, inputs=[state["artifacts"]["prices"]], outputs=[])


def t_build_features(state, run_date):
    P = _paths(state, run_date)
    prices, uni = _read(state["artifacts"]["prices"]), pd.read_csv(state["artifacts"]["universe"])
    feats = build_features(prices, uni)
    part = feats[feats["date"] == pd.Timestamp(state["asof"])]
    if len(part) < 30:
        raise ValueError(f"only {len(part)} eligible names on {state['asof']}")
    P["feat"].mkdir(parents=True, exist_ok=True)
    part.to_parquet(P["feat"] / "features.parquet", index=False)
    state["artifacts"]["features"] = str(P["feat"] / "features.parquet"); state["gates"]["features_built"] = True
    return dict(names=int(len(part)), asof=state["asof"], inputs=[state["artifacts"]["prices"], state["artifacts"]["universe"]],
                outputs=[str(P["feat"] / "features.parquet")])


def t_validate_pit(state, run_date):
    prices, uni = _read(state["artifacts"]["prices"]), pd.read_csv(state["artifacts"]["universe"])
    ok = bool(check_no_lookahead(prices, uni, frac=0.97))
    state["gates"]["pit_ok"] = ok
    return dict(passed=ok, test="features at an earlier date rebuilt from truncated data must be identical",
                inputs=[state["artifacts"]["prices"]], outputs=[])


def _model_bundle():
    b = joblib.load(MODEL_PATH)
    return b["model"], b["features"], C.sha256_file(MODEL_PATH)[:8]


def t_score_universe(state, run_date):
    P = _paths(state, run_date); asof = pd.Timestamp(state["asof"])
    model, cols, msha = _model_bundle()
    part = _read(state["artifacts"]["features"])
    lab = _read("data/processed/labelled.parquet")
    cut = _cutoff_and_window(_read(state["artifacts"]["prices"])["date"].to_numpy(), asof, lab)
    cal = _clean(lab[lab["date"] <= pd.Timestamp(cut)], cols)
    cal = cal[cal["date"].isin(np.sort(cal["date"].unique())[-WINDOW:])]
    s_cal, y_cal = model.predict(cal[cols].to_numpy()), cal["label"].to_numpy()
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(s_cal.reshape(-1, 1), y_cal)        # rolling calibration
    p_cal = platt.predict_proba(s_cal.reshape(-1, 1))[:, 1]
    q = float(qhat_from(np.where(y_cal == 1, 1 - p_cal, p_cal), ALPHA_SET))
    part = _clean(part, cols)
    s = model.predict(part[cols].to_numpy()); p = platt.predict_proba(s.reshape(-1, 1))[:, 1]
    null = np.sort(s_cal[y_cal == 0]); n0 = len(null)
    pv = (1 + (n0 - np.searchsorted(null, s, side="left"))) / (n0 + 1)                       # conformal p-values
    pct = pd.Series(s).rank(pct=True, method="first").to_numpy()
    out = pd.DataFrame({"Date": str(asof.date()), "Symbol": part["symbol"].to_numpy(), "Sector": part["sector"].to_numpy(),
                        "Score": s, "RankPct": pct, "Decile": np.clip(np.ceil((1 - pct) * 10), 1, 10).astype(int),
                        "PropOutperform": p, "Conformal_In": (1 - p) <= q + TOL, "BH_Selected": bh_select(pv, ALPHA_BH),
                        "ModelID": f"LMART_{msha}"}).sort_values("Symbol")
    P["scores"].mkdir(parents=True, exist_ok=True)
    f = P["scores"] / "scores.csv"
    out.to_csv(f, index=False, float_format="%.8f")                    # fixed formatting -> byte-stable file
    meta = P["scores"] / "scores_meta.json"
    meta.write_text(json.dumps({"inference_timestamp": C.utcnow(), "model_sha8": msha, "calib_window_end": str(pd.Timestamp(cut).date()),
                                "calib_rows": int(len(cal)), "platt_slope": float(platt.coef_[0, 0]), "q_hat": q,
                                "alpha_set": ALPHA_SET, "alpha_bh": ALPHA_BH, "code_commit": C.git_sha()}, indent=2))
    state["artifacts"].update(scores=str(f), scores_meta=str(meta)); state["gates"]["scores_ok"] = True
    return dict(names=int(len(out)), scores_sha256=C.sha256_file(f), platt_slope=round(float(platt.coef_[0, 0]), 4),
                q_hat=round(q, 5), n_conformal_in=int(out["Conformal_In"].sum()), n_bh_selected=int(out["BH_Selected"].sum()),
                calib_window_end=str(pd.Timestamp(cut).date()),
                inputs=[state["artifacts"]["features"], "data/processed/labelled.parquet", str(MODEL_PATH)], outputs=[str(f), str(meta)])


def t_compute_ic_report(state, run_date):
    P = _paths(state, run_date); asof = pd.Timestamp(state["asof"])
    model, cols, msha = _model_bundle()
    lab = _read("data/processed/labelled.parquet")
    cut = _cutoff_and_window(_read(state["artifacts"]["prices"])["date"].to_numpy(), asof, lab)
    lab = _clean(lab[lab["date"] <= pd.Timestamp(cut)], cols)
    d = np.sort(lab["date"].unique()); ev_d = d[-EVAL_WIN:]; fit_d = d[max(0, len(d) - EVAL_WIN - WINDOW - LABEL_H):len(d) - EVAL_WIN - LABEL_H]
    fit, ev = lab[lab["date"].isin(fit_d)], lab[lab["date"].isin(ev_d)]
    s_f, s_e = model.predict(fit[cols].to_numpy()), model.predict(ev[cols].to_numpy())
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(s_f.reshape(-1, 1), fit["label"].to_numpy())
    p_f, p_e = platt.predict_proba(s_f.reshape(-1, 1))[:, 1], platt.predict_proba(s_e.reshape(-1, 1))[:, 1]
    y_f, y_e = fit["label"].to_numpy(), ev["label"].to_numpy()
    q = qhat_from(np.where(y_f == 1, 1 - p_f, p_f), ALPHA_SET)
    cover = np.where(y_e == 1, (1 - p_e) <= q + TOL, p_e <= q + TOL).mean()
    ics = ic_summary(ic_by_date(ev.assign(_s=s_e), "_s"))
    rep = {"asof": state["asof"], "eval_dates": int(len(ev_d)), "eval_window": [str(pd.Timestamp(ev_d[0]).date()), str(pd.Timestamp(ev_d[-1]).date())],
           "mean_rank_ic": float(ics["mean_ic"]), "ic_ir": float(ics["ic_ir"]), "t_nonoverlap": float(ics["t_nonoverlap"]), "hit_rate": float(ics["hit"]),
           "ece_out_of_time": float(ece(p_e, y_e)), "conformal_coverage_alpha20": float(cover), "platt_slope": float(platt.coef_[0, 0]),
           "skill_flag": "significant" if ics["t_nonoverlap"] >= 2 else "NOT significant (t < 2): treat the ranking as weak evidence",
           "note": "short evaluation window; t-stat on ~12 non-overlapping points is very noisy"}
    P["reports"].mkdir(parents=True, exist_ok=True)
    f = P["reports"] / "ic_report.json"; f.write_text(json.dumps(rep, indent=2))
    ok = all(np.isfinite([rep["mean_rank_ic"], rep["ic_ir"], rep["ece_out_of_time"]])) and rep["eval_dates"] >= 100
    state["artifacts"]["ic_report"] = str(f); state["gates"]["ic_report_ok"] = bool(ok); state["ic_report"] = rep
    return dict(passed=bool(ok), **{k: round(v, 4) if isinstance(v, float) else v for k, v in rep.items() if k in
                ("mean_rank_ic", "ic_ir", "t_nonoverlap", "ece_out_of_time", "conformal_coverage_alpha20", "skill_flag")},
                inputs=["data/processed/labelled.parquet", str(MODEL_PATH)], outputs=[str(f)])


def t_pii_scan(state, run_date):
    res = [C.pii_scan_df(pd.read_csv(state["artifacts"][k]), k) for k in ("scores", "universe")]
    clean = all(r["clean"] for r in res)
    state["gates"]["pii_clean"] = clean
    return dict(clean=clean, tables=[{k: r[k] for k in ("table", "rows_scanned", "clean")} for r in res],
                findings=[x for r in res for x in r["findings"]], inputs=[state["artifacts"]["scores"], state["artifacts"]["universe"]], outputs=[])


def t_write_model_card(state, run_date):
    model, cols, msha = _model_bundle(); rep = state["ic_report"]
    meta = json.loads(Path(state["artifacts"]["scores_meta"]).read_text())
    cmp_f = Path("outputs/day6_model_comparison.csv"); oos = {"source": "outputs/day6_model_comparison.csv (not found)"}
    chal = "see outputs/day6_model_comparison.csv"
    if cmp_f.exists():
        c = pd.read_csv(cmp_f); r = c[c["model"] == "listwise_lambdarank"]
        if len(r):
            oos = {k: round(float(r[k].iloc[0]), 4) for k in ("mean_ic", "ic_ir", "t_nonoverlap", "ndcg@10", "decile_spread") if k in r}
            oos["period"] = "TEST 2022-02 onward (trained on data up to " + FIT_END + ")"
        chal = "; ".join(f"{m}: IC {v:.4f}" for m, v in zip(c["model"], c["mean_ic"]))
    card = {"model_id": f"LMART_{msha}", "created": C.utcnow(),
            "intended_use": "Research shortlist ranking for Indian equities; NOT investment advice; not a price forecast",
            "universe": f"Nifty 500 (today's constituents; survivorship-biased); {pd.read_csv(state['artifacts']['universe']).shape[0]} names in file",
            "train_period": f"{pd.Timestamp('2016-01-11').date()} to {FIT_END}", "label": "1 if 21-day forward return beats that day's cross-sectional median",
            "features": list(cols), "cv": "expanding-window purged CV, embargo 21d; final model fit once on FIT block",
            "ensemble": "single LightGBM lambdarank (the equal-weight rank blend is evaluated offline in day7.py)",
            "champion_challenger": chal, "oos_metrics": oos,
            "live_metrics": {k: rep[k] for k in ("eval_window", "mean_rank_ic", "ic_ir", "t_nonoverlap", "hit_rate", "skill_flag")},
            "calibration": {"method": "Platt refit on trailing 504 labelled dates + split conformal (alpha 0.2) + BH selection (alpha 0.8)",
                            "ece_out_of_time": round(rep["ece_out_of_time"], 4), "conformal_coverage_alpha20": round(rep["conformal_coverage_alpha20"], 4),
                            "platt_slope_today": round(meta["platt_slope"], 4)},
            "known_limitations": ["Survivorship bias: today's constituents only; free data cannot give historical membership",
                                  "Price/volume features only: no point-in-time fundamentals (value, quality, revisions)",
                                  "Weak skill: out-of-sample rank IC about 0.03, calibrated probabilities stay within ~0.49-0.52",
                                  "A static Platt map fitted on 2020-21 was inverted in 2022+; rolling recalibration is mandatory",
                                  "Signal is strongest in liquid-poor / smaller names and weak in financials, metals, oil & gas, construction materials",
                                  "Rank autocorrelation ~0.37 at 21 days: high turnover; costs not yet netted in this card",
                                  "Model is not refit rolling yet; trained on data up to " + FIT_END],
            "approved_by": state.get("approver") or "", "approved_on": C.utcnow()[:10] if state.get("approver") else "",
            "code_commit": C.git_sha(), "data_snapshot": C.sha256_file(state["artifacts"]["prices"])[:16]}
    ok, missing = C.card_complete(card)
    P = Path("model_cards"); P.mkdir(exist_ok=True)
    jf, mf = P / f"{card['model_id']}_{run_date}.json", P / f"{card['model_id']}_{run_date}.md"
    jf.write_text(json.dumps(card, indent=2, default=str)); mf.write_text(C.card_to_markdown(card), encoding="utf-8")
    state["artifacts"]["model_card"] = str(jf); state["gates"]["model_card_ok"] = ok
    return dict(complete=ok, missing=missing, card=str(jf), inputs=[state["artifacts"]["ic_report"], state["artifacts"]["scores_meta"]], outputs=[str(jf), str(mf)])


def t_verify_lineage(state, run_date):
    ev = C.lineage_events(state["run_id"]); produced = {}
    for e in ev:
        for o in e["outputs"]:
            produced[o["path"]] = o["sha256"]
    bad = []
    for name, path in state["artifacts"].items():
        key = str(path).replace("\\", "/")
        if name in ("universe",) and key not in produced:
            continue
        if produced.get(key) != C.sha256_file(path):
            bad.append(name)
    state["gates"]["lineage_ok"] = not bad
    return dict(passed=not bad, events=len(ev), artifacts_checked=len(state["artifacts"]), unlinked=bad, inputs=[], outputs=[])


def t_verify_audit(state, run_date):
    ok, n, bad = C.verify_chain(state["audit_path"])
    state["gates"]["audit_ok"] = ok
    return dict(passed=ok, records=n, first_bad_line=bad, inputs=[], outputs=[])


def t_publish_scores(state, run_date):
    P = _paths(state, run_date); P["pub"].mkdir(parents=True, exist_ok=True)
    sc = pd.read_csv(state["artifacts"]["scores"])
    sc.to_csv(P["pub"] / "scores.csv", index=False, float_format="%.8f")
    top = sc.sort_values("Score", ascending=False).head(20)
    short = pd.concat([sc[sc["BH_Selected"]], top]).drop_duplicates("Symbol").sort_values("Score", ascending=False)
    short["Reason"] = np.where(short["BH_Selected"], "BH_selected (FDR-controlled)", "top20_by_score")
    short.to_csv(P["pub"] / "shortlist.csv", index=False, float_format="%.8f")
    return dict(published=str(P["pub"]), shortlist_names=int(len(short)), inputs=[state["artifacts"]["scores"]],
                outputs=[str(P["pub"] / "scores.csv"), str(P["pub"] / "shortlist.csv")])


def build_tools():
    S = {"run_date": {"type": "date"}}
    T = [Tool("ingest_prices", "DataEngineer", S, t_ingest_prices, cost=2),
         Tool("dq_checks", "DataEngineer", S, t_dq_checks, requires=[], cost=1),
         Tool("build_features", "Feature", S, t_build_features, ["dq_ok"], cost=5),
         Tool("validate_pit", "Feature", S, t_validate_pit, ["dq_ok", "features_built"], cost=8),
         Tool("score_universe", "Modelling", S, t_score_universe, ["pit_ok"], cost=5),
         Tool("compute_ic_report", "Modelling", S, t_compute_ic_report, ["pit_ok"], cost=5),
         Tool("pii_scan", "Compliance", S, t_pii_scan, ["scores_ok"], cost=1),
         Tool("write_model_card", "Compliance", S, t_write_model_card, ["ic_report_ok", "pii_clean"], cost=1),
         Tool("verify_lineage", "Compliance", S, t_verify_lineage, ["model_card_ok"], cost=1),
         Tool("verify_audit", "Compliance", S, t_verify_audit, [], cost=1),
         Tool("publish_scores", "Orchestrator", S, t_publish_scores,
              ["pit_ok", "scores_ok", "ic_report_ok", "pii_clean", "model_card_ok", "lineage_ok", "audit_ok"], requires_approval=True, cost=2)]
    return {t.name: t for t in T}


THOUGHTS = {"ingest_prices": "Land an immutable raw snapshot as known on the run date.",
            "dq_checks": "Raw data must pass quality checks before any feature is written.",
            "build_features": "Build point-in-time cross-sectional features for the run date.",
            "validate_pit": "Prove no look-ahead: rebuild an earlier date from truncated data and compare.",
            "score_universe": "Score with the ranker; refit Platt on the trailing window; add conformal set + BH selection.",
            "compute_ic_report": "An IC / calibration report is mandatory before anything is published.",
            "pii_scan": "No personal data may sit in the outputs.",
            "write_model_card": "Generate the governance model card from the metrics; incomplete card blocks deployment.",
            "verify_lineage": "Every artefact must be traceable to its inputs by SHA-256.",
            "verify_audit": "The audit hash-chain must be intact before a state-changing action.",
            "publish_scores": "Publish the shortlist (needs human approval and every gate green)."}


def plan(goal, run_date):
    """Planner: a fixed plan. An LLM planner can replace this function (same output: list of (agent, tool, args))."""
    order = [("DataEngineer", "ingest_prices"), ("DataEngineer", "dq_checks"), ("Feature", "build_features"), ("Feature", "validate_pit"),
             ("Modelling", "score_universe"), ("Modelling", "compute_ic_report"), ("Compliance", "pii_scan"),
             ("Compliance", "write_model_card"), ("Compliance", "verify_lineage"), ("Compliance", "verify_audit"),
             ("Orchestrator", "publish_scores")]
    return [(a, t, {"run_date": run_date}) for a, t in order]


# =====================================================================  agent loop
def new_state(lake=LAKE, audit_path=C.AUDIT_PATH, approver=None):
    return {"gates": {}, "artifacts": {}, "lake": Path(lake), "run_id": str(uuid.uuid4()), "audit_path": Path(audit_path), "approver": approver}


def execute(agent, tool_name, args, state, guard, verbose=True):
    ok, reason = guard.check(agent, tool_name, args, state)
    if not ok:
        C.append_audit(agent, tool_name, args, {"reason": reason}, status="blocked", path=state["audit_path"])
        if verbose:
            print(f"  [{agent}] {tool_name}  ->  BLOCKED: {reason}")
        return "blocked", reason
    tool = guard.tools[tool_name]; guard.steps += 1; guard.spent += tool.cost; t0 = time.time()
    try:
        res = tool.fn(state, **args)
    except Exception as e:
        C.append_audit(agent, tool_name, args, {"error": repr(e)}, status="error", path=state["audit_path"])
        if verbose:
            print(f"  [{agent}] {tool_name}  ->  ERROR: {e!r}")
        return "error", repr(e)
    if res.get("inputs") or res.get("outputs"):
        C.emit_lineage(tool_name, res.get("inputs", []), res.get("outputs", []), state["run_id"])
    C.append_audit(agent, tool_name, args, res, status="call", path=state["audit_path"])
    if verbose:
        brief = {k: v for k, v in res.items() if k not in ("inputs", "outputs", "checks", "tables", "findings")}
        print(f"  [{agent}] {tool_name}  ({time.time() - t0:.1f}s)  ->  {json.dumps(brief, default=str)[:230]}")
    return "ok", res


def run_agent(goal, run_date, approved=(), approver=None, lake=LAKE, audit_path=C.AUDIT_PATH, verbose=True):
    tools = build_tools(); guard = Guardrails(tools, approved=approved); state = new_state(lake, audit_path, approver)
    print(f"GOAL: {goal}\nrun_id {state['run_id']} | run_date {run_date} | approved actions: {sorted(approved) or 'none'}\n")
    log = []
    for agent, tool, args in plan(goal, run_date):
        if verbose:
            print(f"THOUGHT ({agent}): {THOUGHTS[tool]}")
        status, res = execute(agent, tool, args, state, guard, verbose)
        log.append({"agent": agent, "tool": tool, "status": status})
        if status == "error" or (status == "ok" and tool == "dq_checks" and not res["passed"]):
            print("  HALT: pipeline stopped (error or failed data-quality gate)."); break
    ok, n, bad = C.verify_chain(state["audit_path"])
    summary = {"run_id": state["run_id"], "run_date": run_date, "asof": state.get("asof"), "steps": log, "gates": state["gates"],
               "artifacts": {k: {"path": v, "sha256": C.sha256_file(v)} for k, v in state["artifacts"].items()},
               "audit_chain_ok": ok, "audit_records": n}
    Path("audit").mkdir(exist_ok=True)
    Path(f"audit/run_summary_{run_date}.json").write_text(json.dumps(summary, indent=2))
    print(f"\nGATES: {state['gates']}\nAUDIT CHAIN intact: {ok} ({n} records) | summary: audit/run_summary_{run_date}.json")
    return state, summary


# =====================================================================  reproducibility + demo
def reproduce(run_date):
    """Re-run the data->features->score steps from the RAW file into a separate lake and compare SHA-256 of the scores."""
    orig = Path(f"lake/scores/dt={run_date}/scores.csv")
    if not orig.exists():
        sys.exit(f"Run the pipeline for {run_date} first (python agent_pipeline.py run --run-date {run_date}).")
    shutil.rmtree("lake_repro", ignore_errors=True)
    tools = build_tools(); guard = Guardrails(tools); st = new_state("lake_repro", "audit/repro_audit.jsonl")
    Path("audit/repro_audit.jsonl").unlink(missing_ok=True)
    for ag, tl in [("DataEngineer", "ingest_prices"), ("DataEngineer", "dq_checks"), ("Feature", "build_features"), ("Feature", "validate_pit"), ("Modelling", "score_universe")]:
        s, r = execute(ag, tl, {"run_date": run_date}, st, guard)
        if s != "ok":
            sys.exit("reproduction failed")
    new = Path(f"lake_repro/scores/dt={run_date}/scores.csv")
    h0, h1 = C.sha256_file(orig), C.sha256_file(new)
    ev = {"run_date": run_date, "original_sha256": h0, "rerun_sha256": h1, "byte_identical": h0 == h1, "rows": int(len(pd.read_csv(new))),
          "checked_at": C.utcnow()}
    Path(f"audit/reproducibility_{run_date}.json").write_text(json.dumps(ev, indent=2))
    C.append_audit("Compliance", "reproducibility_check", {"run_date": run_date}, ev)
    print(f"\nREPRODUCIBILITY {run_date}: original {h0[:16]}...  re-run {h1[:16]}...  BYTE-IDENTICAL: {h0 == h1}")
    return ev


def demo_guardrails():
    path = Path("audit/demo_audit.jsonl"); path.unlink(missing_ok=True)
    tools = build_tools(); state = new_state("lake_demo", path)
    print("Guardrail demo (nothing here touches real data):")
    g = Guardrails(tools)
    cases = [("DataEngineer", "publish_scores", {"run_date": "2026-06-30"}, "wrong agent"),
             ("Orchestrator", "publish_scores", {"run_date": "2026-06-30"}, "gates not passed + no approval"),
             ("Feature", "build_features", {"run_date": "30/06/2026"}, "bad argument format"),
             ("DataEngineer", "delete_bucket", {"bucket": "prod"}, "tool not registered"),
             ("Feature", "build_features", {"run_date": "2026-06-30", "drop_checks": True}, "unexpected argument")]
    for a, t, args, why in cases:
        print(f" case: {why}"); execute(a, t, args, state, g)
    g2 = Guardrails(tools, approved={"publish_scores"}, max_steps=0)
    print(" case: step cap"); execute("DataEngineer", "ingest_prices", {"run_date": "2026-06-30"}, state, g2)
    g3 = Guardrails(tools, approved={"publish_scores"})
    print(" case: approved but gates still red"); execute("Orchestrator", "publish_scores", {"run_date": "2026-06-30"}, state, g3)
    ok, n, bad = C.verify_chain(path); print(f"\nAudit chain before tampering: intact={ok} ({n} records)")
    lines = path.read_text().splitlines(); rec = json.loads(lines[1]); rec["status"] = "call"
    lines[1] = json.dumps(rec, sort_keys=True); path.write_text("\n".join(lines) + "\n")
    ok2, n2, bad2 = C.verify_chain(path); print(f"After editing record 2 (blocked -> call): intact={ok2}, first bad line = {bad2}  <- tampering detected")
    return ok and not ok2


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--run-date"); r.add_argument("--approve", nargs="*", default=[]); r.add_argument("--approver", default=None)
    q = sp.add_parser("reproduce"); q.add_argument("--run-date", required=True)
    sp.add_parser("demo-guardrails")
    a = ap.parse_args()
    if a.cmd == "demo-guardrails":
        demo_guardrails(); return
    run_date = a.run_date or str(_read("data/raw/prices.parquet")["date"].max().date())
    if a.cmd == "run":
        run_agent("Score the Indian equity universe, audit it, and publish a shortlist", run_date, set(a.approve), a.approver)
    else:
        reproduce(a.run_date)


if __name__ == "__main__":
    main()