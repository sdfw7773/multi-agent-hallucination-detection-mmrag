"""成本记账 v2：每一次模型调用都落 SQLite（默认 ledger.db）。

设计目标（2026-01-02 按评审重写）：
1. 可审计：价格存入 pricing / pricing_log 表，不再只活在内存；调价留痕。
2. 不造假：token 或价格缺失时，对应字段写 NULL，并在 summary 里给出缺失计数，
   绝不用 0 冒充「已知为零」。
3. 防污染：latency 范围校验、负数 token 拒收、cache_hit=1 时强制 cost=0 且不记延迟。
4. 可批量：record_many 单事务写入；WAL + busy_timeout 缓解多进程锁。
5. 可导出：export_csv 供论文表格与对账使用。

表结构版本 SCHEMA_VERSION=1（项目尚无数据，改结构趁现在；日后升版需迁移）。
字段：ts(UTC,毫秒) / run_id / stage / model / in_tokens / out_tokens / cost /
      latency_ms / note / cache_hit / request_id
"""
from __future__ import annotations

import csv
import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MAX_LATENCY_MS = 24 * 3600 * 1000  # 超过视为脏数据

SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,
    run_id      TEXT,
    stage       TEXT,
    model       TEXT,
    in_tokens   INTEGER CHECK (in_tokens IS NULL OR in_tokens >= 0),
    out_tokens  INTEGER CHECK (out_tokens IS NULL OR out_tokens >= 0),
    cost        REAL,
    latency_ms  REAL,
    note        TEXT,
    cache_hit   INTEGER NOT NULL DEFAULT 0 CHECK (cache_hit IN (0, 1)),
    request_id  TEXT
);
CREATE TABLE IF NOT EXISTS pricing (
    model          TEXT PRIMARY KEY,
    input_per_mtok  REAL NOT NULL,
    output_per_mtok REAL NOT NULL,
    updated_ts      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pricing_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    model      TEXT NOT NULL,
    input_per_mtok  REAL NOT NULL,
    output_per_mtok REAL NOT NULL,
    ts         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    started_ts TEXT NOT NULL,
    config     TEXT
);
"""


class LedgerError(RuntimeError):
    """记账失败的统一异常类型。"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def connect(path: str = "ledger.db", timeout: float = 30.0) -> sqlite3.Connection:
    """打开账本（WAL 模式 + 忙等超时），并按需初始化表结构。"""
    conn = sqlite3.connect(path, timeout=timeout)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        log.warning(
            "账本 schema 版本不一致（库=%s，代码=%s）；项目初期可直接重建 ledger.db",
            version,
            SCHEMA_VERSION,
        )
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
    return conn


def register_run(conn: sqlite3.Connection, run_id: str, config: dict | None = None) -> None:
    """登记一次实验运行（run_id + 配置快照），供后续分组与复现追溯。"""
    conn.execute(
        "INSERT OR IGNORE INTO runs(run_id, started_ts, config) VALUES (?,?,?)",
        (run_id, _utcnow(), json.dumps(config, ensure_ascii=False, sort_keys=True) if config else None),
    )
    conn.commit()


def set_pricing(
    conn: sqlite3.Connection, model: str, input_per_mtok: float, output_per_mtok: float
) -> None:
    """登记 / 更新某模型单价（元 / 百万 tokens），同时写入调价日志。"""
    ts = _utcnow()
    model_key = model.strip()
    conn.execute(
        "INSERT INTO pricing(model, input_per_mtok, output_per_mtok, updated_ts)"
        " VALUES (?,?,?,?) ON CONFLICT(model) DO UPDATE SET"
        " input_per_mtok=excluded.input_per_mtok,"
        " output_per_mtok=excluded.output_per_mtok, updated_ts=excluded.updated_ts",
        (model_key, input_per_mtok, output_per_mtok, ts),
    )
    conn.execute(
        "INSERT INTO pricing_log(model, input_per_mtok, output_per_mtok, ts) VALUES (?,?,?,?)",
        (model_key, input_per_mtok, output_per_mtok, ts),
    )
    conn.commit()
    log.info("已登记价格 model=%s in=%.4f out=%.4f 元/百万tokens", model_key, input_per_mtok, output_per_mtok)


def get_pricing(conn: sqlite3.Connection, model: str) -> Optional[tuple[float, float]]:
    """按模型名取当前单价（大小写与首尾空格不敏感）；未配置返回 None。"""
    row = conn.execute(
        "SELECT input_per_mtok, output_per_mtok FROM pricing WHERE lower(model)=lower(?)",
        (model.strip(),),
    ).fetchone()
    return (row[0], row[1]) if row else None


def _prepare(conn: sqlite3.Connection, rec: dict) -> tuple:
    """把一条记录整理成入库元组，并做全部校验/口径处理。"""
    usage = rec.get("usage") or {}
    tin = usage.get("prompt_tokens")
    tout = usage.get("completion_tokens")
    note = rec.get("note")

    if usage and (tin is None or tout is None):
        note = (note + "；" if note else "") + "usage 字段缺失，token 记 NULL、成本未计"
        log.warning(note)
    for name, v in (("prompt_tokens", tin), ("completion_tokens", tout)):
        if v is not None and v < 0:
            log.warning("%s 为负数（%s），按 NULL 处理", name, v)
            if name == "prompt_tokens":
                tin = None
            else:
                tout = None

    cache_hit = 1 if rec.get("cache_hit") else 0
    latency = rec.get("latency_ms")
    if latency is not None and (latency < 0 or latency > MAX_LATENCY_MS):
        log.warning("latency_ms 越界（%s），按 NULL 处理", latency)
        latency = None
    if cache_hit:
        # 缓存命中：零成本、回放延迟无意义，一律不记
        latency = None

    cost = rec.get("cost")
    if cost is not None:
        note = (note + "；" if note else "") + "成本为手工指定"
    elif cache_hit:
        cost = 0.0
    elif tin is not None and tout is not None:
        price = get_pricing(conn, rec.get("model") or "")
        if price:
            cost = tin / 1e6 * price[0] + tout / 1e6 * price[1]
        else:
            note = (note + "；" if note else "") + "模型未配置价格，成本记 NULL"
            log.warning("%s model=%s", note, rec.get("model"))

    return (
        _utcnow(),
        rec.get("run_id"),
        rec.get("stage"),
        rec.get("model"),
        tin,
        tout,
        cost,
        latency,
        note,
        cache_hit,
        rec.get("request_id"),
    )


def _insert_one(conn: sqlite3.Connection, values: tuple) -> None:
    conn.execute(
        "INSERT INTO ledger(ts, run_id, stage, model, in_tokens, out_tokens,"
        " cost, latency_ms, note, cache_hit, request_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        values,
    )


def record(conn: sqlite3.Connection, **rec) -> Optional[float]:
    """写入一条调用记录，返回成本（未计价则为 None）。失败抛 LedgerError。"""
    values = _prepare(conn, rec)
    try:
        _insert_one(conn, values)
        conn.commit()
    except sqlite3.Error as exc:
        log.error("记账写入失败：%s", exc)
        raise LedgerError(f"记账失败：{exc}") from exc
    return values[6]


def safe_record(conn: sqlite3.Connection, **rec) -> bool:
    """记账失败不抛异常（批量实验防中断），返回是否成功。"""
    try:
        record(conn, **rec)
        return True
    except Exception as exc:
        log.error("记账失败（已忽略，继续实验）：%s", exc)
        return False


def record_many(conn: sqlite3.Connection, records: Iterable[dict]) -> int:
    """单事务批量写入，返回条数。失败整体回滚并抛 LedgerError。"""
    values = [_prepare(conn, r) for r in records]
    try:
        conn.executemany(
            "INSERT INTO ledger(ts, run_id, stage, model, in_tokens, out_tokens,"
            " cost, latency_ms, note, cache_hit, request_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            values,
        )
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        log.error("批量记账失败，已回滚：%s", exc)
        raise LedgerError(f"批量记账失败：{exc}") from exc
    return len(values)


def summary(conn: sqlite3.Connection, run_id: Optional[str] = None) -> dict:
    """汇总：次数 / token / 成本 / 缓存命中，并明确给出未计价与缺 token 的条数。"""
    where, args = (" WHERE run_id=?", (run_id,)) if run_id else ("", ())
    row = conn.execute(
        "SELECT COUNT(*),"
        " COALESCE(SUM(in_tokens),0), COALESCE(SUM(out_tokens),0), COALESCE(SUM(cost),0),"
        " COALESCE(SUM(cache_hit),0),"
        " SUM(CASE WHEN cost IS NULL THEN 1 ELSE 0 END),"
        " SUM(CASE WHEN in_tokens IS NULL OR out_tokens IS NULL THEN 1 ELSE 0 END)"
        " FROM ledger" + where,
        args,
    ).fetchone()
    return {
        "calls": row[0],
        "in_tokens": row[1],
        "out_tokens": row[2],
        "cost": row[3],
        "cache_hits": row[4],
        "unpriced_calls": row[5],
        "missing_token_calls": row[6],
    }


def export_csv(conn: sqlite3.Connection, path: str, run_id: Optional[str] = None) -> int:
    """导出账本为 CSV（可按 run_id 过滤），返回导出行数。"""
    where, args = (" WHERE run_id=?", (run_id,)) if run_id else ("", ())
    rows = conn.execute(
        "SELECT ts, run_id, stage, model, in_tokens, out_tokens, cost,"
        " latency_ms, note, cache_hit, request_id FROM ledger" + where,
        args,
    ).fetchall()
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["ts", "run_id", "stage", "model", "in_tokens", "out_tokens", "cost",
             "latency_ms", "note", "cache_hit", "request_id"]
        )
        w.writerows(rows)
    return len(rows)
