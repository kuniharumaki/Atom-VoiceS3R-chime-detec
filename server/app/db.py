from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import config

BUILTIN_CLASSES = [
    ("Noise", "誤検知 / ノイズ", "#94a3b8", 1),
    ("Genkan", "玄関チャイム", "#f59e0b", 1),
    ("Entrance", "エントランス", "#10b981", 1),
]


JST = timezone(timedelta(hours=9))


def jst_now_iso() -> str:
    return datetime.now(JST).isoformat(timespec="seconds")


utc_now_iso = jst_now_iso


def to_jst_iso(value: str | None) -> str | None:
    if not value:
        return value
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(JST).isoformat(timespec="seconds")
    except ValueError:
        return value


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sound_classes (
                name TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                color TEXT NOT NULL DEFAULT '#38bdf8',
                is_builtin INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                boot_id INTEGER NOT NULL DEFAULT 0,
                device_event_id INTEGER NOT NULL DEFAULT 0,
                source TEXT NOT NULL DEFAULT 'device',
                datetime_str TEXT NOT NULL,
                predicted_class TEXT NOT NULL DEFAULT 'Noise',
                baseline_result TEXT NOT NULL DEFAULT '',
                confidence REAL NOT NULL DEFAULT 0.0,
                prototype_sim REAL NOT NULL DEFAULT 0.0,
                published_mqtt INTEGER NOT NULL DEFAULT 0,
                reason TEXT NOT NULL DEFAULT '',
                timeline TEXT NOT NULL DEFAULT '',
                max_amp REAL NOT NULL DEFAULT 0.0,
                features_json TEXT NOT NULL,
                audio_filename TEXT NOT NULL DEFAULT '',
                label TEXT DEFAULT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_events_device_uid
            ON events(boot_id, device_event_id)
            WHERE boot_id > 0 AND device_event_id > 0;
            CREATE INDEX IF NOT EXISTS idx_events_label ON events(label);
            CREATE INDEX IF NOT EXISTS idx_events_created_at ON events(created_at DESC);

            CREATE TABLE IF NOT EXISTS models (
                version INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                classes_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                model_json TEXT NOT NULL,
                deployed_at TEXT DEFAULT NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        now = jst_now_iso()
        for name, display_name, color, is_builtin in BUILTIN_CLASSES:
            conn.execute(
                """
                INSERT OR IGNORE INTO sound_classes (name, display_name, color, is_builtin, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, display_name, color, is_builtin, now),
            )

        defaults = {
            "device_ip": config.DEFAULT_DEVICE_IP,
            "mqtt_host": config.DEFAULT_MQTT_HOST,
            "mqtt_port": str(config.DEFAULT_MQTT_PORT),
            "mqtt_topic": config.DEFAULT_MQTT_TOPIC,
            "last_boot_id": "0",
            "last_device_event_id": "0",
        }
        for k, v in defaults.items():
            conn.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))

        _migrate_timestamps_to_jst(conn)
        conn.commit()
    finally:
        conn.close()


def _migrate_timestamps_to_jst(conn: sqlite3.Connection) -> None:
    """Idempotently convert legacy +00:00 UTC timestamps in SQLite rows to +09:00 JST."""
    for row in conn.execute("SELECT name, created_at FROM sound_classes WHERE created_at LIKE '%+00:00'").fetchall():
        conn.execute("UPDATE sound_classes SET created_at = ? WHERE name = ?", (to_jst_iso(row["created_at"]), row["name"]))

    for row in conn.execute(
        "SELECT version, created_at, deployed_at, model_json FROM models "
        "WHERE created_at LIKE '%+00:00' OR deployed_at LIKE '%+00:00'"
    ).fetchall():
        new_created = to_jst_iso(row["created_at"])
        new_deployed = to_jst_iso(row["deployed_at"])
        try:
            m_dict = json.loads(row["model_json"])
            if m_dict.get("trained_at"):
                m_dict["trained_at"] = to_jst_iso(m_dict["trained_at"])
            new_model_json = json.dumps(m_dict)
        except Exception:
            new_model_json = row["model_json"]
        conn.execute(
            "UPDATE models SET created_at = ?, deployed_at = ?, model_json = ? WHERE version = ?",
            (new_created, new_deployed, new_model_json, row["version"]),
        )

    for row in conn.execute(
        "SELECT id, source, datetime_str, created_at FROM events WHERE created_at LIKE '%+00:00'"
    ).fetchall():
        old_created = row["created_at"]
        new_created = to_jst_iso(old_created)
        new_dt_str = row["datetime_str"]
        if (
            row["source"] in ("seed", "upload")
            and new_created
            and row["datetime_str"] == old_created[:19].replace("T", " ")
        ):
            new_dt_str = new_created[:19].replace("T", " ")
        conn.execute(
            "UPDATE events SET datetime_str = ?, created_at = ? WHERE id = ?",
            (new_dt_str, new_created, row["id"]),
        )


def get_settings(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    return {row["key"]: row["value"] for row in rows}


def update_settings(conn: sqlite3.Connection, updates: dict[str, Any]) -> dict[str, str]:
    for k, v in updates.items():
        if v is None:
            continue
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (k, str(v)),
        )
    conn.commit()
    return get_settings(conn)


def list_classes(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT sc.name, sc.display_name, sc.color, sc.is_builtin, sc.created_at,
               COUNT(e.id) AS labeled_count
        FROM sound_classes sc
        LEFT JOIN events e ON e.label = sc.name
        GROUP BY sc.name
        ORDER BY sc.is_builtin DESC, CASE WHEN sc.name = 'Noise' THEN 0 ELSE 1 END, sc.created_at ASC
        """
    ).fetchall()
    return [dict(r) for r in rows]


def add_class(conn: sqlite3.Connection, name: str, display_name: str, color: str = "#38bdf8") -> dict[str, Any]:
    clean_name = name.strip()
    if not clean_name or len(clean_name) > 23 or not all(c.isalnum() or c in ("_", "-") for c in clean_name):
        raise ValueError("クラス名は英数字・ハイフン・アンダースコア（23文字以内）で指定してください")
    now = jst_now_iso()
    conn.execute(
        "INSERT INTO sound_classes (name, display_name, color, is_builtin, created_at) VALUES (?, ?, ?, 0, ?)",
        (clean_name, display_name.strip() or clean_name, color, now),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM sound_classes WHERE name = ?", (clean_name,)).fetchone()
    return dict(row)


def delete_class(conn: sqlite3.Connection, name: str) -> None:
    if name == "Noise":
        raise ValueError("Noise クラスは削除できません")
    row = conn.execute("SELECT is_builtin FROM sound_classes WHERE name = ?", (name,)).fetchone()
    if not row:
        raise ValueError("クラスが見つかりません")
    if row["is_builtin"]:
        raise ValueError("初期クラスは削除できません")
    conn.execute("UPDATE events SET label = NULL WHERE label = ?", (name,))
    conn.execute("DELETE FROM sound_classes WHERE name = ?", (name,))
    conn.commit()


def insert_event(
    conn: sqlite3.Connection,
    *,
    boot_id: int,
    device_event_id: int,
    source: str,
    datetime_str: str,
    predicted_class: str,
    baseline_result: str,
    confidence: float,
    prototype_sim: float,
    published_mqtt: bool,
    reason: str,
    timeline: str,
    max_amp: float,
    features: list[float],
    audio_filename: str,
    label: str | None = None,
    notes: str = "",
) -> int:
    now = jst_now_iso()
    if boot_id > 0 and device_event_id > 0:
        existing = conn.execute(
            "SELECT id FROM events WHERE boot_id = ? AND device_event_id = ?",
            (boot_id, device_event_id),
        ).fetchone()
        if existing:
            return int(existing["id"])

    cur = conn.execute(
        """
        INSERT INTO events (
            boot_id, device_event_id, source, datetime_str,
            predicted_class, baseline_result, confidence, prototype_sim,
            published_mqtt, reason, timeline, max_amp, features_json,
            audio_filename, label, notes, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            boot_id,
            device_event_id,
            source,
            datetime_str,
            predicted_class,
            baseline_result,
            float(confidence),
            float(prototype_sim),
            1 if published_mqtt else 0,
            reason,
            timeline,
            float(max_amp),
            json.dumps(features),
            audio_filename,
            label,
            notes,
            now,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def list_events(
    conn: sqlite3.Connection,
    *,
    label_filter: str = "all",
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    where_clause = ""
    params: list[Any] = []

    if label_filter == "unlabeled":
        where_clause = "WHERE label IS NULL"
    elif label_filter == "labeled":
        where_clause = "WHERE label IS NOT NULL"
    elif label_filter == "published":
        where_clause = "WHERE published_mqtt = 1"
    elif label_filter == "blocked":
        where_clause = "WHERE published_mqtt = 0"
    elif label_filter != "all":
        where_clause = "WHERE label = ?"
        params.append(label_filter)

    total = int(conn.execute(f"SELECT COUNT(*) FROM events {where_clause}", params).fetchone()[0])
    rows = conn.execute(
        f"SELECT * FROM events {where_clause} ORDER BY id DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        d["published_mqtt"] = bool(d["published_mqtt"])
        d["features"] = json.loads(d.pop("features_json"))
        items.append(d)
    return items, total


def get_event(conn: sqlite3.Connection, event_id: int) -> dict[str, Any] | None:
    r = conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["published_mqtt"] = bool(d["published_mqtt"])
    d["features"] = json.loads(d.pop("features_json"))
    return d


def update_event_label(conn: sqlite3.Connection, event_id: int, label: str | None, notes: str | None = None) -> dict[str, Any]:
    if label is not None and label != "":
        exists = conn.execute("SELECT 1 FROM sound_classes WHERE name = ?", (label,)).fetchone()
        if not exists:
            raise ValueError(f"Unknown sound class: {label}")
    else:
        label = None

    if notes is not None:
        conn.execute("UPDATE events SET label = ?, notes = ? WHERE id = ?", (label, notes, event_id))
    else:
        conn.execute("UPDATE events SET label = ? WHERE id = ?", (label, event_id))
    conn.commit()
    ev = get_event(conn, event_id)
    if not ev:
        raise ValueError("Event not found")
    return ev


def delete_event(conn: sqlite3.Connection, event_id: int, audio_dir: Path | None = None) -> None:
    ev = get_event(conn, event_id)
    if not ev:
        raise ValueError("Event not found")
    if ev["audio_filename"]:
        target = (audio_dir or config.AUDIO_DIR) / ev["audio_filename"]
        if target.exists():
            target.unlink()
    conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
    conn.commit()


def _parse_event_jst_datetime(datetime_str: str, created_at: str) -> datetime:
    ds = (datetime_str or "").strip()
    if len(ds) >= 19 and ds.startswith("20"):
        try:
            return datetime.strptime(ds[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=JST)
        except ValueError:
            pass
    dt = datetime.fromisoformat(created_at)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=JST)
    return dt.astimezone(JST)


def parse_cutoff_jst(before_str: str) -> datetime:
    raw = (before_str or "").strip()
    if not raw:
        raise ValueError("基準日時を指定してください")
    try:
        dt = datetime.fromisoformat(raw.replace(" ", "T"))
    except ValueError as exc:
        raise ValueError(f"日時の形式が不正です: {before_str}") from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=JST)
    return dt.astimezone(JST)


def bulk_update_labels(conn: sqlite3.Connection, event_ids: list[int], label: str | None) -> int:
    clean_ids = sorted({int(i) for i in event_ids if int(i) > 0})
    if not clean_ids:
        return 0
    if label is not None and label != "":
        exists = conn.execute("SELECT 1 FROM sound_classes WHERE name = ?", (label,)).fetchone()
        if not exists:
            raise ValueError(f"Unknown sound class: {label}")
        target_label: str | None = label
    else:
        target_label = None

    placeholders = ",".join("?" for _ in clean_ids)
    cur = conn.execute(
        f"UPDATE events SET label = ? WHERE id IN ({placeholders})",
        [target_label, *clean_ids],
    )
    conn.commit()
    return int(cur.rowcount)


def bulk_delete_events(
    conn: sqlite3.Connection,
    event_ids: list[int],
    audio_dir: Path | None = None,
) -> dict[str, int]:
    clean_ids = sorted({int(i) for i in event_ids if int(i) > 0})
    if not clean_ids:
        return {"deleted": 0, "freed_bytes": 0}

    base_dir = audio_dir or config.AUDIO_DIR
    placeholders = ",".join("?" for _ in clean_ids)
    rows = conn.execute(
        f"SELECT id, audio_filename FROM events WHERE id IN ({placeholders})",
        clean_ids,
    ).fetchall()

    freed_bytes = 0
    for row in rows:
        fname = row["audio_filename"]
        if fname:
            target = base_dir / fname
            if target.exists():
                try:
                    freed_bytes += target.stat().st_size
                except OSError:
                    pass
                target.unlink()

    cur = conn.execute(f"DELETE FROM events WHERE id IN ({placeholders})", clean_ids)
    conn.commit()
    return {"deleted": int(cur.rowcount), "freed_bytes": int(freed_bytes)}


def cleanup_unlabeled_events_before(
    conn: sqlite3.Connection,
    before_str: str,
    *,
    include_published: bool = False,
    dry_run: bool = False,
    audio_dir: Path | None = None,
) -> dict[str, Any]:
    cutoff_dt = parse_cutoff_jst(before_str)
    base_dir = audio_dir or config.AUDIO_DIR

    sql = "SELECT id, datetime_str, created_at, audio_filename FROM events WHERE label IS NULL"
    if not include_published:
        sql += " AND published_mqtt = 0"
    rows = conn.execute(sql).fetchall()

    matched_ids: list[int] = []
    estimated_bytes = 0
    for row in rows:
        ev_dt = _parse_event_jst_datetime(row["datetime_str"], row["created_at"])
        if ev_dt <= cutoff_dt:
            matched_ids.append(int(row["id"]))
            fname = row["audio_filename"]
            if fname:
                target = base_dir / fname
                if target.exists():
                    try:
                        estimated_bytes += target.stat().st_size
                    except OSError:
                        pass

    cutoff_fmt = cutoff_dt.strftime("%Y-%m-%d %H:%M:%S")
    if dry_run:
        return {
            "dry_run": True,
            "matched": len(matched_ids),
            "estimated_bytes": int(estimated_bytes),
            "cutoff_jst": cutoff_fmt,
        }

    res = bulk_delete_events(conn, matched_ids, audio_dir=base_dir)
    return {
        "dry_run": False,
        "deleted": res["deleted"],
        "freed_bytes": res["freed_bytes"],
        "cutoff_jst": cutoff_fmt,
    }


def get_latest_model(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM models ORDER BY version DESC LIMIT 1").fetchone()
    if not row:
        return None
    return _hydrate_model_row(row)


def get_model(conn: sqlite3.Connection, version: int) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM models WHERE version = ?", (version,)).fetchone()
    if not row:
        return None
    return _hydrate_model_row(row)


def list_models(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT version, created_at, classes_json, metrics_json, deployed_at FROM models ORDER BY version DESC LIMIT 20").fetchall()
    out = []
    for r in rows:
        out.append(
            {
                "version": r["version"],
                "created_at": r["created_at"],
                "classes": json.loads(r["classes_json"]),
                "metrics": json.loads(r["metrics_json"]),
                "deployed_at": r["deployed_at"],
            }
        )
    return out


def _hydrate_model_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "version": row["version"],
        "created_at": row["created_at"],
        "classes": json.loads(row["classes_json"]),
        "metrics": json.loads(row["metrics_json"]),
        "model": json.loads(row["model_json"]),
        "deployed_at": row["deployed_at"],
    }


def save_model(
    conn: sqlite3.Connection,
    classes: list[str],
    metrics: dict[str, Any],
    model_dict: dict[str, Any],
) -> int:
    now = jst_now_iso()
    cur = conn.execute(
        "INSERT INTO models (created_at, classes_json, metrics_json, model_json) VALUES (?, ?, ?, ?)",
        (now, json.dumps(classes), json.dumps(metrics), json.dumps(model_dict)),
    )
    version = int(cur.lastrowid)
    model_dict["version"] = version
    model_dict["trained_at"] = now
    conn.execute("UPDATE models SET model_json = ? WHERE version = ?", (json.dumps(model_dict), version))
    conn.commit()
    return version


def mark_model_deployed(conn: sqlite3.Connection, version: int) -> None:
    conn.execute("UPDATE models SET deployed_at = ? WHERE version = ?", (jst_now_iso(), version))
    conn.commit()
