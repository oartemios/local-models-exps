#!/usr/bin/env python3
"""Сбор телеметрии агентов этапа W2 (только чтение; без текстов переписки).

Источники:
- OpenCode SQLite DB (session_v2 / session_message / session_part);
- OpenCode HTTP API /api/session/{id}, /api/model (лимиты контекста, тарифы);
- Herdr hc get/ls (метаданные терминалов);
- наблюдения экрана лидера (ctx% детей) — передаются файлом observations.json.

Не сохраняет: тексты сообщений, исходники, секреты, пути с именем пользователя.
Неизвестные значения — null. Запуск: python3 collect.py <out.json> [observations.json]
"""
import base64
import json
import pathlib
import sqlite3
import subprocess
import sys
import time
import urllib.request

HOME = pathlib.Path.home()
DB = HOME / ".local/share/opencode/opencode.db"
SVC = HOME / ".local/state/opencode/service.json"
PROJECT_MARKER = "local-models-exps"
W2_START_MS = 1797513000000  # 2026-12-17 ~20:10 local, до старта сессии лидера

ROLE_BY_AGENT = {
    "hc-dev": "developer",
    "hc-reviewer": "reviewer",
    "build": "leader",
}


def api_get(path):
    svc = json.loads(SVC.read_text())
    auth = base64.b64encode(f"opencode:{svc['password']}".encode()).decode()
    req = urllib.request.Request(
        svc["url"] + path, headers={"Authorization": "Basic " + auth}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def model_limits():
    out = {}
    try:
        for m in api_get("/api/model")["data"]:
            key = f"{m.get('providerID')}/{m.get('id')}"
            out[key] = {
                "context_limit": (m.get("limit") or {}).get("context"),
                "output_limit": (m.get("limit") or {}).get("output"),
                "cost_catalog": m.get("cost"),
            }
    except Exception as exc:
        out["_error"] = str(exc)[:120]
    return out


def hc_json(args):
    try:
        r = subprocess.run(
            ["hc", *args, "--json"], capture_output=True, text=True, timeout=30
        )
        return json.loads(r.stdout) if r.stdout.strip() else None
    except Exception:
        return None


def session_rows(db):
    q = """SELECT id, title, agent, model, cost, tokens_input, tokens_output,
           tokens_reasoning, tokens_cache_read, tokens_cache_write,
           time_created, time_updated, parent_id
           FROM session_v2
           WHERE directory LIKE ? AND time_created > ?
           ORDER BY time_created"""
    return db.execute(q, (f"%{PROJECT_MARKER}%", W2_START_MS)).fetchall()


def per_session(db, sid):
    msg = db.execute(
        "SELECT type, count(*), min(time_created), max(time_created) "
        "FROM session_message WHERE session_id=? GROUP BY type",
        (sid,),
    ).fetchall()
    counts = {t: c for t, c, _, _ in msg}
    times = [x for _, _, a, b in msg for x in (a, b) if x]
    tools = db.execute(
        "SELECT json_extract(data,'$.name'), count(*) FROM session_part "
        "WHERE session_id=? AND type='tool' GROUP BY 1",
        (sid,),
    ).fetchall()
    tool_errors = db.execute(
        "SELECT count(*) FROM session_part WHERE session_id=? AND type='tool' "
        "AND json_extract(data,'$.state.status')='error'",
        (sid,),
    ).fetchone()[0]
    compactions = db.execute(
        "SELECT count(*) FROM session_message WHERE session_id=? AND "
        "(data LIKE '%\"compaction\"%' OR data LIKE '%\"summary\":true%')",
        (sid,),
    ).fetchone()[0]
    return {
        "model_requests_assistant_messages": counts.get("assistant", 0),
        "user_messages": counts.get("user", 0),
        "tool_calls_total": sum(c for _, c in tools),
        "tool_calls_by_name": dict(tools),
        "tool_errors": tool_errors,
        "compactions_observed": compactions,
        "provider_retries": None,  # не наблюдается в DB/API/журналах
        "first_message_ms": min(times) if times else None,
        "last_message_ms": max(times) if times else None,
    }


def leader_cycle_dynamics(db, leader_sid, boundaries):
    """Сообщения/инструменты лидера по окнам циклов (токены per-msg недоступны)."""
    out = []
    for name, start_ms, end_ms in boundaries:
        m = db.execute(
            "SELECT count(*) FROM session_message WHERE session_id=? AND "
            "type='assistant' AND time_created>=? AND time_created<?",
            (leader_sid, start_ms, end_ms),
        ).fetchone()[0]
        t = db.execute(
            "SELECT count(*) FROM session_part WHERE session_id=? AND "
            "type='tool' AND time_created>=? AND time_created<?",
            (leader_sid, start_ms, end_ms),
        ).fetchone()[0]
        out.append(
            {
                "window": name,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "leader_assistant_messages": m,
                "leader_tool_calls": t,
                "leader_tokens_delta": None,
            }
        )
    return out


def main():
    out_path = pathlib.Path(sys.argv[1])
    observations = {}
    if len(sys.argv) > 2:
        observations = json.loads(pathlib.Path(sys.argv[2]).read_text())
    db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    limits = model_limits()
    rows = session_rows(db)
    sessions = []
    leader_sid = None
    for (sid, title, agent, model_json, cost, ti, to, tr, tcr, tcw,
         tc, tu, parent) in rows:
        model = json.loads(model_json) if model_json else {}
        key = f"{model.get('providerID')}/{model.get('id')}"
        lim = limits.get(key, {})
        role = ROLE_BY_AGENT.get(agent, agent)
        if role == "leader":
            leader_sid = sid
        entry = {
            "session_id": sid,
            "role": role,
            "agent_profile": agent,
            "model": key,
            "model_variant": model.get("variant"),
            "parent_session_id": parent,
            "title_label": title,
            "time_created_ms": tc,
            "time_updated_ms": tu,
            "duration_ms": tu - tc,
            "cost_session": cost,
            "tokens_cumulative": {
                "input": ti, "output": to, "reasoning": tr,
                "cache_read": tcr, "cache_write": tcw,
            },
            "context_limit_tokens": lim.get("context_limit"),
            "context_current_tokens": None,
            "context_current_pct": None,
            "context_initial_tokens": None,
            "system_instructions_tokens": None,
            "tools_definition_tokens": None,
            "quota_remaining": None,
        }
        entry.update(per_session(db, sid))
        obs = observations.get(sid, {})
        for k in ("context_current_pct", "context_current_tokens",
                  "context_initial_tokens", "screen_observed_at_ms",
                  "terminal_address"):
            if k in obs:
                entry[k] = obs[k]
        if entry["context_current_pct"] is not None and entry["context_limit_tokens"]:
            entry["context_current_tokens"] = round(
                entry["context_current_pct"] / 100 * entry["context_limit_tokens"]
            )
            entry["context_current_tokens_derived"] = True
        sessions.append(entry)
    boundaries = observations.get("_cycle_boundaries", [])
    dynamics = (
        leader_cycle_dynamics(db, leader_sid, boundaries)
        if leader_sid and boundaries else []
    )
    overhead = None
    window = observations.get("_collection_window")
    if leader_sid and window:
        m = db.execute(
            "SELECT count(*) FROM session_message WHERE session_id=? AND "
            "type='assistant' AND time_created>=? AND time_created<=?",
            (leader_sid, window[0], window[1]),
        ).fetchone()[0]
        t = db.execute(
            "SELECT count(*) FROM session_part WHERE session_id=? AND "
            "type='tool' AND time_created>=? AND time_created<=?",
            (leader_sid, window[0], window[1]),
        ).fetchone()[0]
        overhead = {
            "window_ms": window,
            "leader_assistant_messages": m,
            "leader_tool_calls": t,
            "leader_tokens_delta": None,
            "note": "сбор выполняется лидером в той же сессии; токены сбора "
                    "отдельно не наблюдаются (per-msg токенов нет)",
        }
    briefs = {}
    brief_dir = pathlib.Path(
        "/private/var/folders/qm/d8xdbm1j4w96y2_8n3z6kkjr0000gp/T/opencode/w2"
    )
    if brief_dir.is_dir():
        for p in sorted(brief_dir.glob("brief-*.txt")):
            briefs[p.name] = {
                "bytes": p.stat().st_size,
                "tokens_approx": p.stat().st_size // 4,
            }
    hc_ls = hc_json(["ls"])
    terminals = []
    if hc_ls and "terminals" in hc_ls:
        for t in hc_ls["terminals"]:
            terminals.append(
                {
                    "address": t.get("address"),
                    "name": t.get("name"),
                    "agent": t.get("agent"),
                    "state": t.get("state"),
                    "parent": t.get("parent"),
                    "created_ms": t.get("created_ms"),
                    "finished_ms": t.get("finished_ms"),
                    "turn": t.get("turn"),
                    "sessions": list((t.get("records") or {}).keys()),
                }
            )
    snapshot = {
        "schema": "w2-agent-telemetry/1",
        "collected_at_ms": int(time.time() * 1000),
        "collected_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": observations.get("_stage", "unknown"),
        "project": PROJECT_MARKER,
        "sources": {
            "db": "opencode.db (session_v2, session_message, session_part), read-only",
            "api": "OpenCode /api/session/{id}, /api/model (v2.5.1)",
            "herdr": "hc ls --json",
            "observations": "наблюдения экрана лидера (ctx%), файл observations.json",
        },
        "limitations": [
            "/context/usage и /context/raw: HTTP 404 в OpenCode 2.5.1 — недоступны",
            "per-request/per-message токены в DB/API/журналах отсутствуют: "
            "динамика контекста в токенах по циклам не восстановима (null)",
            "system instructions/tools в токенах отдельно не наблюдаются (null)",
            "provider retries и quota remaining не наблюдаются (null)",
            "compactions: явных маркеров в DB нет; 0 observed не гарантирует отсутствия",
            "duration_ms — окно сессии по БД, включает простой; доставка отчётов "
            "лидеру могла быть позже time_updated",
            "context_current_tokensderived = pct × limit (приближение по экрану)",
            "стоимость: cost сессий 0.0 (alibaba-token-plan не тарифицирует); "
            "тарифы openai в каталоге — справочно",
        ],
        "model_limits": limits,
        "sessions": sessions,
        "leader_cycle_dynamics": dynamics,
        "leader_to_subagent_briefs": briefs,
        "herdr_terminals_live": terminals,
        "telemetry_collection_overhead": overhead,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {len(sessions)} sessions)")


if __name__ == "__main__":
    main()