from pathlib import Path

from backend import db
from backend.services.notes import language_hints_for_source, structured_to_document


def test_arabic_document_rendering():
    title, html, plain, outline = structured_to_document(
        {
            "document_language": "ar",
            "document_direction": "rtl",
            "title": "ملاحظات النحو",
            "subtitle": "الدرس الأول",
            "abstract": "ملخص موجز للدرس.",
            "sections": [
                {
                    "title": "أقسام الكلام",
                    "paragraphs": ["ينقسم الكلام إلى اسم وفعل وحرف."],
                    "bullets": ["الاسم", "الفعل", "الحرف"],
                    "examples": ["جَاءَ الطَّالِبُ."],
                    "callout": "احفظ التعريف قبل الأمثلة.",
                    "source_start": "00:10",
                    "source_end": "00:20",
                }
            ],
            "revision_questions": ["ما أقسام الكلام؟"],
            "closing_summary": "راجع الأمثلة مع التعريفات.",
        },
        output_language="ar",
        source_language="ar",
    )
    assert title == "ملاحظات النحو"
    assert 'dir="rtl"' in html
    assert 'lang="ar"' in html
    assert "أسئلة المراجعة" in html
    assert "أقسام الكلام" in html
    assert "ينقسم الكلام" in plain
    assert outline[0]["start"] == "00:10"


def test_english_document_remains_ltr():
    _, html, _, _ = structured_to_document(
        {"title": "English notes", "sections": [{"title": "Section", "paragraphs": ["Text"]}]},
        output_language="en",
        source_language="en",
    )
    assert 'dir="ltr"' in html
    assert "Overview" not in html  # no abstract was supplied


def test_source_language_presets():
    assert language_hints_for_source("ar") == ["ar"]
    assert language_hints_for_source("ar-en") == ["ar", "en"]
    assert language_hints_for_source("ar-ur") == ["ar", "ur"]
    assert language_hints_for_source("auto") == []


def test_database_has_arabic_project_columns(tmp_path, monkeypatch):
    test_db = tmp_path / "arabic-ready.sqlite3"
    from types import SimpleNamespace
    monkeypatch.setattr(db, "settings", SimpleNamespace(database_path=test_db))
    db.init_db()
    project = db.create_project("درس عربي", "local", "ar", "ar", "ar", "النحو", "detailed")
    assert project["source_language"] == "ar"
    assert project["output_language"] == "ar"
