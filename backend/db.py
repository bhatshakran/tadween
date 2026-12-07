from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import settings

_DB_LOCK = threading.RLock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(settings.database_path, timeout=30.0, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    with _DB_LOCK, connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                pipeline TEXT NOT NULL CHECK (pipeline IN ('cloud', 'local')),
                source_language TEXT NOT NULL DEFAULT 'ar',
                output_language TEXT NOT NULL DEFAULT 'ar',
                language_hints TEXT NOT NULL DEFAULT 'ar',
                keywords TEXT NOT NULL DEFAULT '',
                notes_style TEXT NOT NULL DEFAULT 'detailed',
                status TEXT NOT NULL DEFAULT 'draft',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                kind TEXT NOT NULL CHECK (kind IN ('audio', 'video', 'image')),
                original_name TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                mime_type TEXT NOT NULL DEFAULT '',
                size_bytes INTEGER NOT NULL DEFAULT 0,
                duration_seconds REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'uploaded',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                source_id TEXT REFERENCES sources(id) ON DELETE SET NULL,
                kind TEXT NOT NULL,
                pipeline TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                progress REAL NOT NULL DEFAULT 0,
                stage TEXT NOT NULL DEFAULT 'في الانتظار',
                message TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS transcript_segments (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                sequence INTEGER NOT NULL,
                start_seconds REAL NOT NULL DEFAULT 0,
                end_seconds REAL NOT NULL DEFAULT 0,
                text TEXT NOT NULL,
                confidence REAL,
                language TEXT NOT NULL DEFAULT '',
                pipeline TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(source_id, sequence)
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL UNIQUE REFERENCES projects(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                html TEXT NOT NULL DEFAULT '',
                plain_text TEXT NOT NULL DEFAULT '',
                outline_json TEXT NOT NULL DEFAULT '[]',
                version INTEGER NOT NULL DEFAULT 1,
                generated_by TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_versions (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                title TEXT NOT NULL,
                html TEXT NOT NULL,
                plain_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS usage_events (
                id TEXT PRIMARY KEY,
                project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                operation TEXT NOT NULL,
                input_units REAL NOT NULL DEFAULT 0,
                output_units REAL NOT NULL DEFAULT 0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0,
                meta_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                mime_type TEXT NOT NULL DEFAULT '',
                size_bytes INTEGER NOT NULL,
                total_chunks INTEGER NOT NULL,
                received_chunks INTEGER NOT NULL DEFAULT 0,
                upload_dir TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_sources_project ON sources(project_id);
            CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_segments_project ON transcript_segments(project_id, source_id, sequence);
            CREATE INDEX IF NOT EXISTS idx_usage_project ON usage_events(project_id, created_at DESC);
            """
        )
        # Idempotent migrations for databases created by earlier Tadween builds.
        columns = {str(row[1]) for row in db.execute("PRAGMA table_info(projects)").fetchall()}
        if "source_language" not in columns:
            db.execute("ALTER TABLE projects ADD COLUMN source_language TEXT NOT NULL DEFAULT 'ar'")
        if "output_language" not in columns:
            db.execute("ALTER TABLE projects ADD COLUMN output_language TEXT NOT NULL DEFAULT 'ar'")
        # Older projects used ar,en as their only language signal. Preserve them while making new projects Arabic-first.
        db.execute(
            "UPDATE projects SET source_language = CASE "
            "WHEN language_hints = 'en' THEN 'en' "
            "WHEN language_hints LIKE '%ur%' THEN 'ar-ur' "
            "WHEN language_hints LIKE '%en%' THEN 'ar-en' "
            "ELSE 'ar' END "
            "WHERE source_language IS NULL OR source_language = '' "
            "OR (source_language = 'ar' AND language_hints NOT IN ('', 'ar'))"
        )
        db.execute("UPDATE projects SET output_language='ar' WHERE output_language IS NULL OR output_language=''")


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def create_project(
    title: str,
    pipeline: str,
    source_language: str,
    output_language: str,
    language_hints: str,
    keywords: str,
    notes_style: str,
) -> dict[str, Any]:
    project_id = uuid.uuid4().hex
    now = utc_now()
    with _DB_LOCK, connect() as db:
        db.execute(
            "INSERT INTO projects (id,title,pipeline,source_language,output_language,language_hints,keywords,notes_style,status,created_at,updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (project_id, title, pipeline, source_language, output_language, language_hints, keywords, notes_style, "draft", now, now),
        )
        return _row(db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()) or {}


def list_projects() -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM sources s WHERE s.project_id=p.id) AS source_count,
                   (SELECT COUNT(*) FROM transcript_segments t WHERE t.project_id=p.id) AS segment_count,
                   (SELECT status FROM jobs j WHERE j.project_id=p.id ORDER BY created_at DESC LIMIT 1) AS latest_job_status,
                   (SELECT progress FROM jobs j WHERE j.project_id=p.id ORDER BY created_at DESC LIMIT 1) AS latest_job_progress,
                   (SELECT SUM(estimated_cost_usd) FROM usage_events u WHERE u.project_id=p.id) AS estimated_cost_usd
            FROM projects p
            ORDER BY p.updated_at DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]


def get_project(project_id: str) -> dict[str, Any] | None:
    with connect() as db:
        project = _row(db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone())
        if not project:
            return None
        project["sources"] = [dict(r) for r in db.execute("SELECT * FROM sources WHERE project_id=? ORDER BY created_at", (project_id,)).fetchall()]
        project["jobs"] = [dict(r) for r in db.execute("SELECT * FROM jobs WHERE project_id=? ORDER BY created_at DESC LIMIT 40", (project_id,)).fetchall()]
        project["document"] = _row(db.execute("SELECT * FROM documents WHERE project_id=?", (project_id,)).fetchone())
        project["usage"] = _row(db.execute(
            "SELECT COALESCE(SUM(estimated_cost_usd),0) AS estimated_cost_usd, COUNT(*) AS event_count FROM usage_events WHERE project_id=?",
            (project_id,),
        ).fetchone())
        return project


def update_project(project_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
    allowed = {"title", "pipeline", "source_language", "output_language", "language_hints", "keywords", "notes_style", "status"}
    values = {key: value for key, value in patch.items() if key in allowed}
    if not values:
        return get_project(project_id)
    values["updated_at"] = utc_now()
    clause = ", ".join(f"{key}=?" for key in values)
    with _DB_LOCK, connect() as db:
        db.execute(f"UPDATE projects SET {clause} WHERE id=?", (*values.values(), project_id))
    return get_project(project_id)


def delete_project(project_id: str) -> None:
    with _DB_LOCK, connect() as db:
        db.execute("DELETE FROM projects WHERE id=?", (project_id,))


def create_source(project_id: str, kind: str, original_name: str, stored_path: str, mime_type: str, size_bytes: int) -> dict[str, Any]:
    source_id = uuid.uuid4().hex
    with _DB_LOCK, connect() as db:
        db.execute(
            "INSERT INTO sources (id,project_id,kind,original_name,stored_path,mime_type,size_bytes,status,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (source_id, project_id, kind, original_name, stored_path, mime_type, size_bytes, "uploaded", utc_now()),
        )
        return _row(db.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()) or {}


def get_source(source_id: str) -> dict[str, Any] | None:
    with connect() as db:
        return _row(db.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone())


def update_source(source_id: str, **patch: Any) -> None:
    allowed = {"duration_seconds", "status"}
    values = {key: value for key, value in patch.items() if key in allowed}
    if not values:
        return
    clause = ", ".join(f"{key}=?" for key in values)
    with _DB_LOCK, connect() as db:
        db.execute(f"UPDATE sources SET {clause} WHERE id=?", (*values.values(), source_id))


def create_job(project_id: str, source_id: str | None, kind: str, pipeline: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    job_id = uuid.uuid4().hex
    now = utc_now()
    with _DB_LOCK, connect() as db:
        db.execute(
            "INSERT INTO jobs (id,project_id,source_id,kind,pipeline,status,progress,stage,message,error,payload_json,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (job_id, project_id, source_id, kind, pipeline, "queued", 0.0, "في الانتظار", "", "", json.dumps(payload or {}, ensure_ascii=False), now, now),
        )
        return _row(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()) or {}


def get_job(job_id: str) -> dict[str, Any] | None:
    with connect() as db:
        return _row(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def update_job(job_id: str, **patch: Any) -> None:
    allowed = {"status", "progress", "stage", "message", "error", "payload_json"}
    values = {key: value for key, value in patch.items() if key in allowed}
    values["updated_at"] = utc_now()
    clause = ", ".join(f"{key}=?" for key in values)
    with _DB_LOCK, connect() as db:
        db.execute(f"UPDATE jobs SET {clause} WHERE id=?", (*values.values(), job_id))


def recover_interrupted_jobs() -> list[str]:
    with _DB_LOCK, connect() as db:
        db.execute("UPDATE jobs SET status='queued', stage='استئناف بعد إعادة التشغيل', updated_at=? WHERE status='running'", (utc_now(),))
        return [str(r["id"]) for r in db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at").fetchall()]


def replace_segments(source_id: str, project_id: str, pipeline: str, segments: list[dict[str, Any]]) -> None:
    now = utc_now()
    with _DB_LOCK, connect() as db:
        db.execute("DELETE FROM transcript_segments WHERE source_id=?", (source_id,))
        db.executemany(
            "INSERT INTO transcript_segments (id,project_id,source_id,sequence,start_seconds,end_seconds,text,confidence,language,pipeline,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    uuid.uuid4().hex,
                    project_id,
                    source_id,
                    index,
                    float(segment.get("start", 0)),
                    float(segment.get("end", 0)),
                    str(segment.get("text", "")).strip(),
                    segment.get("confidence"),
                    str(segment.get("language", "")),
                    pipeline,
                    now,
                )
                for index, segment in enumerate(segments)
                if str(segment.get("text", "")).strip()
            ],
        )
        db.execute("UPDATE projects SET updated_at=?, status='transcribed' WHERE id=?", (now, project_id))


def append_text_segment(source_id: str, project_id: str, pipeline: str, text: str, language: str = "") -> None:
    with _DB_LOCK, connect() as db:
        seq = int(db.execute("SELECT COALESCE(MAX(sequence),-1)+1 FROM transcript_segments WHERE source_id=?", (source_id,)).fetchone()[0])
        db.execute(
            "INSERT INTO transcript_segments (id,project_id,source_id,sequence,start_seconds,end_seconds,text,confidence,language,pipeline,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, project_id, source_id, seq, 0, 0, text.strip(), None, language, pipeline, utc_now()),
        )
        db.execute("UPDATE projects SET updated_at=?, status='transcribed' WHERE id=?", (utc_now(), project_id))


def get_segments(project_id: str) -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            """
            SELECT t.*, s.original_name, s.kind
            FROM transcript_segments t
            JOIN sources s ON s.id=t.source_id
            WHERE t.project_id=?
            ORDER BY s.created_at, t.sequence
            """,
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def update_segment(segment_id: str, text: str) -> dict[str, Any] | None:
    with _DB_LOCK, connect() as db:
        db.execute("UPDATE transcript_segments SET text=? WHERE id=?", (text.strip(), segment_id))
        return _row(db.execute("SELECT * FROM transcript_segments WHERE id=?", (segment_id,)).fetchone())


def upsert_document(project_id: str, title: str, html: str, plain_text: str, outline: list[dict[str, Any]], generated_by: str, create_version: bool = True) -> dict[str, Any]:
    now = utc_now()
    with _DB_LOCK, connect() as db:
        existing = db.execute("SELECT * FROM documents WHERE project_id=?", (project_id,)).fetchone()
        if existing:
            version = int(existing["version"]) + 1 if create_version else int(existing["version"])
            if create_version and (existing["html"] != html or existing["title"] != title):
                db.execute(
                    "INSERT INTO document_versions (id,document_id,version,title,html,plain_text,created_at) VALUES (?,?,?,?,?,?,?)",
                    (uuid.uuid4().hex, existing["id"], int(existing["version"]), existing["title"], existing["html"], existing["plain_text"], now),
                )
            db.execute(
                "UPDATE documents SET title=?,html=?,plain_text=?,outline_json=?,version=?,generated_by=?,updated_at=? WHERE project_id=?",
                (title, html, plain_text, json.dumps(outline, ensure_ascii=False), version, generated_by, now, project_id),
            )
        else:
            document_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO documents (id,project_id,title,html,plain_text,outline_json,version,generated_by,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (document_id, project_id, title, html, plain_text, json.dumps(outline, ensure_ascii=False), 1, generated_by, now, now),
            )
        db.execute("UPDATE projects SET updated_at=?, status='ready' WHERE id=?", (now, project_id))
        return _row(db.execute("SELECT * FROM documents WHERE project_id=?", (project_id,)).fetchone()) or {}


def get_document(project_id: str) -> dict[str, Any] | None:
    with connect() as db:
        document = _row(db.execute("SELECT * FROM documents WHERE project_id=?", (project_id,)).fetchone())
        if document:
            try:
                document["outline"] = json.loads(document.pop("outline_json", "[]"))
            except json.JSONDecodeError:
                document["outline"] = []
        return document


def list_document_versions(project_id: str) -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute(
            "SELECT v.* FROM document_versions v JOIN documents d ON d.id=v.document_id WHERE d.project_id=? ORDER BY v.version DESC LIMIT 30",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def record_usage(project_id: str | None, provider: str, model: str, operation: str, input_units: float, output_units: float, estimated_cost_usd: float, meta: dict[str, Any] | None = None) -> None:
    with _DB_LOCK, connect() as db:
        db.execute(
            "INSERT INTO usage_events (id,project_id,provider,model,operation,input_units,output_units,estimated_cost_usd,meta_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, project_id, provider, model, operation, input_units, output_units, estimated_cost_usd, json.dumps(meta or {}, ensure_ascii=False), utc_now()),
        )


def create_upload(filename: str, mime_type: str, size_bytes: int, total_chunks: int, upload_dir: Path) -> dict[str, Any]:
    upload_id = uuid.uuid4().hex
    with _DB_LOCK, connect() as db:
        db.execute(
            "INSERT INTO uploads (id,filename,mime_type,size_bytes,total_chunks,received_chunks,upload_dir,created_at) VALUES (?,?,?,?,?,?,?,?)",
            (upload_id, filename, mime_type, size_bytes, total_chunks, 0, str(upload_dir), utc_now()),
        )
        return _row(db.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone()) or {}


def get_upload(upload_id: str) -> dict[str, Any] | None:
    with connect() as db:
        return _row(db.execute("SELECT * FROM uploads WHERE id=?", (upload_id,)).fetchone())


def mark_upload_chunk(upload_id: str) -> None:
    with _DB_LOCK, connect() as db:
        db.execute("UPDATE uploads SET received_chunks=received_chunks+1 WHERE id=?", (upload_id,))


def delete_upload(upload_id: str) -> None:
    with _DB_LOCK, connect() as db:
        db.execute("DELETE FROM uploads WHERE id=?", (upload_id,))
