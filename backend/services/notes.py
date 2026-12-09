from __future__ import annotations

import html
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
import threading
import time
from typing import Any, Callable

import bleach

from ..config import settings
from . import llm_service, local_service, quran_verifier, rag_service

ProgressCallback = Callable[[float, str, str], None]

STYLE_GUIDANCE = {
    "detailed": {
        "en": (
            "Act as an exhaustive scholarly scribe (تقييد علمي مستوعب), NOT a summarizer. Preserve EVERY single ruling, "
            "condition, exception, definition, classification, matn passage, Quranic verse, hadith, scholar quote, "
            "khilaf (both rajih and marjuh views), textual variant, analogy, and concrete example spoken by the teacher "
            "in exact chronological order — do NOT condense, merge away, or compress details, and NEVER import external points not spoken by the teacher."
        ),
        "ar": (
            "اعمل كمقيّد علمي مستوعب لا كمختصر: احفظ بتفصيل كامل ووفق التسلسل الزمني كل متن يُقرأ، وكل شرط وقاعدة واستثناء وتعريف وتقسيم ودليل (آية أو حديث أو إجماع أو أثر) وخلاف فقهي (الراجح والمرجوح والتعليل) ونسخة ومثال تطبيقي ذكره المعلم، "
            "دون أي اختصار مخلّ أو دمج يُذهب التفاصيل، ودون أي زيادة من خارج ما نطق به المعلم."
        ),
    },
    "concise": {
        "en": "Create a tight, chronological schematic outline containing only the essential points, definitions, proofs, and classifications taught by the teacher.",
        "ar": "أنشئ خلاصة منظمة ومشجّرة وفق تسلسل الدرس تقتصر على الأفكار والتعريفات والأدلة والتقسيمات الأساسية فقط.",
    },
    "academic": {
        "en": (
            "Create formal, source-locked academic notes with clear numbered conditions/rules, explicit Term: Definition blocks, "
            "visual classification trees, and verified Quranic verses and scholarly quotations in exact lecture order."
        ),
        "ar": (
            "أنشئ ملاحظات علمية منضبطة ومطابقة لتسلسل الدرس: شروط وقواعد مرقمة، وتعريفات بصيغة (المصطلح: الشرح)، "
            "ومشجّرات للتقسيمات، وآيات قرآنية مضبوطة ونقولات علمية موثقة كما وردت في الدرس."
        ),
    },
    "revision": {
        "en": (
            "Create faithful revision notes in lecture sequence with Q&A review, numbered rules/conditions, Term: Definition lines, "
            "visual classification trees, and verified proofs strictly from what the teacher taught."
        ),
        "ar": (
            "أنشئ ملاحظات للمراجعة وفق تسلسل الدرس: مراجعة (س/ج)، نقاط مرقمة، تعريفات (المصطلح: الشرح)، مشجّرات تقسيم، "
            "وأدلة مضبوطة مستمدة حصرًا مما درّسه المعلم."
        ),
    },
    "faithful": {
        "en": (
            "Clean and organize the transcript faithfully in the teacher's exact sequence and wording "
            "(removing only spoken fillers and social chatter), without compressing details or adding outside commentary."
        ),
        "ar": (
            "نظّف التفريغ ورتّبه بأمانة كاملة وفق تسلسل المعلم وعباراته (مع حذف اللوازم الكلامية والتكرار فقط)، "
            "من غير اختصار يضيع الفوائد ولا أي زيادة من خارج الدرس."
        ),
    },
}

SOURCE_LANGUAGE_LABELS = {
    "ar": "Arabic (العربية)",
    "ar-en": "Arabic with English code-switching (العربية والإنجليزية)",
    "ar-ur": "Arabic with Urdu code-switching (العربية والأردية)",
    "en": "English",
    "auto": "auto-detected language",
}

OUTPUT_PROFILES = {
    "ar": {
        "name": "Arabic",
        "lang": "ar",
        "dir": "rtl",
        "instruction": (
            "Write strictly in clear, faithful Arabic matching the teacher's terminology and structure. "
            "Remove only spoken fillers (e.g., يا أخي، طيب، يعني، واضح، تمام) and social greetings/closings. "
            "Do NOT invent introductions, overviews, extra points, or commentary the teacher did not teach."
        ),
        "labels": {
            "kicker": "تدوين علمي",
            "overview": "نظرة عامة",
            "example": "مثال",
            "key_idea": "تنبيه",
            "revision": "أسئلة المراجعة",
            "closing": "الخلاصة",
            "section": "المحور",
            "untitled": "ملاحظات بلا عنوان",
            "generated": "ملاحظات مستخرجة من المصدر",
            "q_badge": "س",
            "a_badge": "ج",
            "kind_revision": "مراجعة",
            "kind_roadmap": "خريطة الدرس",
            "kind_principle": "قاعدة",
            "kind_masalah": "مسألة",
        },
    },
    "en": {
        "name": "English",
        "lang": "en",
        "dir": "ltr",
        "instruction": (
            "Write strictly in clear, faithful English reflecting only what the teacher taught. "
            "Keep exact Arabic Quranic verses and key Arabic technical terms in Arabic alongside English where appropriate. "
            "Do NOT invent introductions, overviews, extra points, or outside commentary."
        ),
        "labels": {
            "kicker": "STUDY NOTES",
            "overview": "Overview",
            "example": "Example",
            "key_idea": "Note",
            "revision": "Revision questions",
            "closing": "Summary",
            "section": "Section",
            "untitled": "Untitled notes",
            "generated": "Source-grounded notes",
            "q_badge": "Q",
            "a_badge": "A",
            "kind_revision": "Revision",
            "kind_roadmap": "Roadmap",
            "kind_principle": "Principle",
            "kind_masalah": "Issue",
        },
    },
    "ar-en": {
        "name": "Arabic with English explanations",
        "lang": "ar",
        "dir": "rtl",
        "instruction": (
            "Use Arabic as the primary language strictly reflecting the teacher's content. "
            "Where helpful, follow key Arabic terms with a brief English gloss in parentheses. "
            "Preserve Quranic verses and scholarly quotes accurately and do not invent external points."
        ),
        "labels": {
            "kicker": "تدوين علمي · STUDY NOTES",
            "overview": "نظرة عامة · Overview",
            "example": "مثال · Example",
            "key_idea": "تنبيه · Note",
            "revision": "أسئلة المراجعة · Revision",
            "closing": "الخلاصة · Summary",
            "section": "المحور",
            "untitled": "ملاحظات بلا عنوان",
            "generated": "ملاحظات عربية مع توضيح إنجليزي",
            "q_badge": "س",
            "a_badge": "ج",
            "kind_revision": "مراجعة",
            "kind_roadmap": "خريطة الدرس",
            "kind_principle": "قاعدة",
            "kind_masalah": "مسألة",
        },
    },
    "ar-ur": {
        "name": "Arabic with Urdu explanations",
        "lang": "ar",
        "dir": "rtl",
        "instruction": (
            "Use Arabic as the primary language strictly reflecting the teacher's content. "
            "Where helpful, follow key Arabic terms with a brief Urdu gloss. "
            "Preserve Quranic verses and scholarly quotes accurately and keep both Arabic and Urdu right-to-left."
        ),
        "labels": {
            "kicker": "تدوين علمي · علمی نوٹس",
            "overview": "نظرة عامة · خلاصہ",
            "example": "مثال · مثال",
            "key_idea": "تنبيه · نکتہ",
            "revision": "أسئلة المراجعة · سوالات",
            "closing": "الخلاصة · خلاصہ",
            "section": "المحور",
            "untitled": "ملاحظات بلا عنوان",
            "generated": "ملاحظات عربية مع توضيح أردي",
            "q_badge": "س",
            "a_badge": "ج",
            "kind_revision": "مراجعة",
            "kind_roadmap": "خريطة الدرس",
            "kind_principle": "قاعدة",
            "kind_masalah": "مسألة",
        },
    },
}

ALLOWED_TAGS = [
    "h1", "h2", "h3", "h4", "p", "strong", "em", "u", "s", "ul", "ol", "li", "blockquote", "cite",
    "table", "thead", "tbody", "tr", "th", "td", "hr", "br", "span", "mark", "code", "pre", "a",
    "div", "section", "aside", "header", "footer", "button", "article", "dl", "dt", "dd",
    "figure", "figcaption", "img",
]
ALLOWED_ATTRIBUTES = {
    "a": ["href", "target", "rel", "class", "data-start", "data-end"],
    "span": ["class", "dir", "lang", "data-start", "data-end", "data-cover-field", "data-placeholder"],
    "div": ["class", "dir", "lang", "data-start", "data-end", "data-kind", "data-source-type", "data-cover-field", "data-placeholder", "data-empty"],
    "section": ["id", "class", "dir", "lang", "data-start", "data-end", "data-kind", "data-cover-page"],
    "aside": ["class", "dir", "lang"],
    "header": ["class", "dir", "lang"],
    "footer": ["class", "dir", "lang"],
    "article": ["class", "dir", "lang"],
    "button": ["class", "type", "data-start", "data-end"],
    "p": ["class", "dir", "lang", "data-start", "data-end", "data-cover-field", "data-placeholder", "data-empty"],
    "h1": ["class", "dir", "lang", "data-cover-field", "data-placeholder"],
    "h2": ["id", "class", "dir", "lang", "data-start", "data-end"],
    "h3": ["id", "class", "dir", "lang", "data-start", "data-end"],
    "ul": ["class", "dir", "lang"],
    "ol": ["class", "dir", "lang"],
    "li": ["class", "dir", "lang"],
    "blockquote": ["class", "dir", "lang", "data-source-type"],
    "cite": ["class", "dir", "lang"],
    "table": ["class", "dir", "lang"],
    "thead": ["class"],
    "tbody": ["class"],
    "tr": ["class"],
    "td": ["class", "dir", "lang"],
    "th": ["class", "dir", "lang"],
    "dl": ["class", "dir", "lang"],
    "dt": ["class", "dir", "lang"],
    "dd": ["class", "dir", "lang", "data-cover-field", "data-placeholder", "data-empty"],
    "figure": ["class", "dir", "lang"],
    "figcaption": ["class", "dir", "lang"],
    "img": ["src", "alt", "class", "width", "height"],
}


def sanitize_html(value: str) -> str:
    return bleach.clean(
        value or "",
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        protocols=["http", "https", "data"],
        strip=True,
    )


def strip_cover_page_html(html_value: str) -> str:
    """Remove any <section class="note-cover-page" ...>...</section> block cleanly."""
    raw = str(html_value or "")
    m = re.search(r'<section\b[^>]*class="[^"]*\bnote-cover-page\b[^"]*"[^>]*>', raw, flags=re.I)
    if not m:
        return raw
    start = m.start()
    depth = 0
    for tag_m in re.finditer(r'</?section\b[^>]*>', raw[start:], flags=re.I):
        tag_str = tag_m.group(0)
        if tag_str.startswith("</"):
            depth -= 1
            if depth <= 0:
                end = start + tag_m.end()
                return (raw[:start] + raw[end:]).strip()
        else:
            depth += 1
    return raw


def resolve_output_language(output_language: str, source_language: str = "ar") -> str:
    output = str(output_language or "ar").strip().lower()
    if output == "same":
        return "en" if source_language == "en" else "ar"
    return output if output in OUTPUT_PROFILES else "ar"


def output_profile(output_language: str, source_language: str = "ar") -> dict[str, Any]:
    return OUTPUT_PROFILES[resolve_output_language(output_language, source_language)]


def source_language_description(source_language: str, language_hints: str = "") -> str:
    key = str(source_language or "ar").strip().lower()
    if key in SOURCE_LANGUAGE_LABELS:
        return SOURCE_LANGUAGE_LABELS[key]
    return language_hints or SOURCE_LANGUAGE_LABELS["auto"]


def language_hints_for_source(source_language: str, fallback: str = "") -> list[str]:
    mapping = {
        "ar": ["ar"],
        "ar-en": ["ar", "en"],
        "ar-ur": ["ar", "ur"],
        "en": ["en"],
        "auto": [],
    }
    key = str(source_language or "auto").strip().lower()
    values = mapping.get(key)
    if values is not None and values:
        return values
    if key == "auto":
        return []
    return [item.strip() for item in str(fallback or "").split(",") if item.strip()]


def split_transcript(segments: list[dict[str, Any]], *, max_chars: int | None = None) -> list[list[dict[str, Any]]]:
    limit = max(1200, int(max_chars or settings.notes_chunk_chars))
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        projected = current_chars + len(text)
        if current and projected > limit:
            groups.append(current)
            current = []
            current_chars = 0
        current.append(segment)
        current_chars += len(text) + 1
    if current:
        groups.append(current)
    return groups


def _timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _clean_timestamp(value: Any) -> str:
    raw = str(value or "").strip()
    m = re.search(r"\d{1,2}:\d{2}(?::\d{2})?", raw)
    if not m:
        return ""
    stamp = m.group(0)
    if re.fullmatch(r"0+:0+(?::0+)?", stamp):
        return ""
    return stamp


def _transcript_text(group: list[dict[str, Any]]) -> str:
    """Format transcript concisely to preserve context tokens for local LLMs."""
    distinct_sources = {str(seg.get("original_name") or "").strip() for seg in group if seg.get("original_name")}
    multi_source = len(distinct_sources) > 1
    lines: list[str] = []
    for segment in group:
        start = float(segment.get("start_seconds", segment.get("start", 0)) or 0)
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        ts = _timestamp(start)
        if multi_source:
            src = str(segment.get("original_name") or "Source")
            lines.append(f"[{ts} | {src}] {text}")
        else:
            lines.append(f"[{ts}] {text}")
    return "\n".join(lines)


def _generate(
    pipeline: str,
    prompt: str,
    project_id: str,
    operation: str,
    *,
    edit: bool = False,
    json_mode: bool = False,
    on_stream_progress: Callable[[int, float], None] | None = None,
) -> str:
    if pipeline == "cloud":
        model = settings.cloud_edit_model if edit else settings.cloud_notes_model
        return llm_service.generate_text(
            prompt,
            project_id=project_id,
            operation=operation,
            model=model,
            json_mode=json_mode,
            on_stream_progress=on_stream_progress,
        )
    model = settings.local_edit_model if edit else settings.local_notes_model
    return local_service.generate_text(prompt, project_id=project_id, operation=operation, model=model, json_mode=json_mode)


def _json_from_text(text: str) -> dict[str, Any] | None:
    try:
        return llm_service.parse_json_payload(text)
    except Exception:
        # Fallback: some local models return a bare JSON array of sections `[...]`
        raw = re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.I)
        cleaned = re.sub(r"```(?:json)?", "", raw, flags=re.I).replace("```", "").strip()
        lo = cleaned.find("[")
        hi = cleaned.rfind("]")
        if lo >= 0 and hi > lo:
            try:
                arr = json.loads(cleaned[lo : hi + 1])
                if isinstance(arr, list) and arr and isinstance(arr[0], dict):
                    return {"sections": arr}
            except Exception:
                pass
        return None


def _normalize_block_dict(raw: Any) -> dict[str, Any] | None:
    """Normalize minor key/type aliases produced by local 7B-8B Arabic LLMs."""
    if isinstance(raw, str):
        val = raw.strip()
        return {"type": "paragraph", "text": val} if val else None
    if not isinstance(raw, dict):
        return None

    b = dict(raw)
    btype = str(b.get("type") or b.get("block_type") or b.get("kind") or "").strip().lower()

    # Map common LLM block type aliases
    type_aliases = {
        "text": "paragraph",
        "prose": "paragraph",
        "para": "paragraph",
        "note": "paragraph",
        "def": "definition",
        "term": "definition",
        "ol": "numbered",
        "ordered": "numbered",
        "numbered_list": "numbered",
        "numbered_items": "numbered",
        "steps": "numbered",
        "list": "bullets",
        "ul": "bullets",
        "bullet": "bullets",
        "bullet_list": "bullets",
        "points": "bullets",
        "quote": "evidence",
        "citation": "evidence",
        "proof": "evidence",
        "daleel": "evidence",
        "quran": "evidence",
        "ayah": "evidence",
        "verse": "evidence",
        "hadith": "evidence",
        "sunnah": "evidence",
        "ijma": "evidence",
        "scholar": "evidence",
        "poetry": "evidence",
        "q&a": "qa",
        "question": "qa",
        "questions": "qa",
        "chart": "tree",
        "classification": "tree",
        "diagram": "tree",
        "compare": "comparison",
    }
    orig_btype = btype
    btype = type_aliases.get(btype, btype)

    # Infer block type from keys if omitted
    if not btype:
        if "branches" in b:
            btype = "tree"
        elif "term" in b and ("text" in b or "definition" in b or "meaning" in b):
            btype = "definition"
        elif "columns" in b:
            btype = "comparison"
        elif "steps" in b and isinstance(b["steps"], list):
            btype = "chain"
        elif "source_type" in b or "attribution" in b or "speaker" in b:
            btype = "evidence"
        elif "items" in b and isinstance(b["items"], list):
            first = b["items"][0] if b["items"] else None
            btype = "qa" if isinstance(first, dict) and ("question" in first or "q" in first) else "bullets"
        elif "text" in b or "content" in b:
            btype = "paragraph"
        else:
            return None

    b["type"] = btype

    # Normalize common text/items keys
    if "text" not in b:
        for alt in ("content", "body", "description", "definition", "meaning", "quote", "statement"):
            if b.get(alt) is not None and str(b.get(alt)).strip():
                b["text"] = str(b.get(alt)).strip()
                break
    if btype in {"numbered", "bullets"} and not isinstance(b.get("items"), list):
        for alt in ("points", "entries", "list", "values", "lines"):
            if isinstance(b.get(alt), list):
                b["items"] = b[alt]
                break
    if btype == "evidence":
        if orig_btype in {"quran", "ayah", "verse"}:
            b["source_type"] = "quran"
        elif orig_btype in {"hadith", "sunnah"}:
            b["source_type"] = "sunnah"
        elif orig_btype in {"ijma", "scholar", "poetry"}:
            b["source_type"] = orig_btype
        elif not b.get("source_type"):
            b["source_type"] = str(b.get("kind") or "scholar")
        if not b.get("attribution"):
            b["attribution"] = str(b.get("speaker") or b.get("source") or b.get("author") or "")
    if btype == "qa":
        if not isinstance(b.get("items"), list) and (b.get("question") or b.get("q")):
            b["items"] = [{"question": str(b.get("question") or b.get("q") or ""), "answer": str(b.get("answer") or b.get("a") or "")}]

    return b


def _normalize_structured_payload(data: Any, *, fallback_title: str = "") -> dict[str, Any] | None:
    """Unwrap alternate top-level wrappers and normalize sections/blocks so valid local outputs never render blank."""
    if not isinstance(data, dict):
        return None

    # Unwrap nested containers like {"document": {...}} or {"notes": {...}}
    for key in ("document", "notes", "data", "result", "study_notes"):
        inner = data.get(key)
        if isinstance(inner, dict) and ("sections" in inner or "blocks" in inner or "title" in inner):
            data = inner
            break

    out = dict(data)
    sections_raw = out.get("sections")

    # Rescue if model returned top-level `blocks` without wrapping inside `sections`
    if not isinstance(sections_raw, list) and isinstance(out.get("blocks"), list):
        sections_raw = [
            {
                "kind": "topic",
                "title": str(out.get("title") or fallback_title or "المحور 1"),
                "source_start": str(out.get("source_start") or ""),
                "source_end": str(out.get("source_end") or ""),
                "blocks": out["blocks"],
            }
        ]

    # Rescue alternate section list names
    if not isinstance(sections_raw, list):
        for alt in ("topics", "parts", "chapters", "items"):
            if isinstance(out.get(alt), list) and out[alt] and isinstance(out[alt][0], dict):
                sections_raw = out[alt]
                break

    if not isinstance(sections_raw, list):
        return None

    norm_sections: list[dict[str, Any]] = []
    for sec in sections_raw:
        if not isinstance(sec, dict):
            continue
        sec_copy = dict(sec)
        sec_title = str(sec_copy.get("title") or sec_copy.get("heading") or sec_copy.get("section_title") or "").strip()
        if sec_title:
            sec_copy["title"] = sec_title
        if isinstance(sec_copy.get("blocks"), list):
            norm_blocks = []
            for blk in sec_copy["blocks"]:
                nb = _normalize_block_dict(blk)
                if nb:
                    norm_blocks.append(nb)
            sec_copy["blocks"] = norm_blocks
        norm_sections.append(sec_copy)

    out["sections"] = norm_sections
    return out


def _count_content_blocks(data: dict[str, Any] | None) -> int:
    if not isinstance(data, dict):
        return 0
    sections = data.get("sections")
    if not isinstance(sections, list):
        return 0
    total = 0
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        blocks = sec.get("blocks")
        if isinstance(blocks, list) and blocks:
            for b in blocks:
                if not isinstance(b, dict):
                    continue
                if any(
                    b.get(k)
                    for k in ("text", "items", "branches", "columns", "steps", "parts", "definition")
                ):
                    total += 1
        else:
            for legacy_k in ("paragraphs", "bullets", "numbered_items", "definitions", "trees", "examples", "quotes"):
                val = sec.get(legacy_k)
                if isinstance(val, list) and val:
                    total += len(val)
    return total


def _build_document_schema_prompt(profile: dict[str, Any], style: str, *, compact: bool = False) -> str:
    revision_extra = ""
    if style == "revision":
        revision_extra = '  "revision_questions": ["short recall question grounded ONLY in what the teacher taught"],\n'

    if compact:
        # Tighter schema prompt for 7B-8B local models (~40% fewer prompt tokens, higher JSON compliance)
        return f"""{{
  "document_language": "{profile['lang']}",
  "document_direction": "{profile['dir']}",
  "lesson_label": "",
  "title": "concise topic title from the transcript",
{revision_extra}  "sections": [
    {{
      "kind": "revision | roadmap | topic | principle | masalah",
      "title": "clear topic/rule heading in exact chronological order",
      "source_start": "MM:SS",
      "source_end": "MM:SS",
      "blocks": [
        {{"type": "definition", "term": "term", "text": "explanation stated by teacher"}},
        {{"type": "tree", "root": "classified concept", "branches": [{{"label": "type 1", "note": ""}}, {{"label": "type 2", "note": ""}}]}},
        {{"type": "numbered", "heading": "optional heading or ''", "items": ["item 1", "item 2"]}},
        {{"type": "bullets", "heading": "", "items": ["point 1", "point 2"]}},
        {{"type": "evidence", "source_type": "quran | sunnah | ijma | scholar | poetry", "attribution": "short source name", "text": "quote or verse", "timestamp": "MM:SS"}},
        {{"type": "example", "label": "مثال", "text": "concrete example from teacher"}},
        {{"type": "qa", "items": [{{"question": "review question", "answer": "answer"}}]}},
        {{"type": "comparison", "title": "", "columns": [{{"heading": "A", "items": ["..."]}}, {{"heading": "B", "items": ["..."]}}]}},
        {{"type": "paragraph", "text": "short prose only if other block types do not fit"}}
      ]
    }}
  ]
}}"""

    return f"""{{
  "document_language": "{profile['lang']}",
  "document_direction": "{profile['dir']}",
  "lesson_label": "lesson number/label ONLY if spoken (e.g., 'الدرس ١١'), else ''",
  "title": "concise chapter/topic title derived directly from the main lesson topic",
{revision_extra}  "sections": [
    {{
      "kind": "revision | roadmap | topic | principle | masalah",
      "title": "clear heading in the exact sequence of the lesson",
      "source_start": "MM:SS",
      "source_end": "MM:SS",
      "blocks": [
        {{
          "type": "qa",
          "items": [
            {{"question": "teacher's review question", "answer": "the verified answer established in the lesson"}}
          ]
        }},
        {{
          "type": "tree",
          "root": "concept being outlined, defined dually, divided, or excluded (e.g., 'الفعل الماضي', 'تعريف التنوين', 'أقسام التأويل', 'أخرج به')",
          "branches": [
            {{
              "label": "branch title (e.g., 'لغةً', 'شرعاً', 'اصطلاحاً', 'أحكامه', 'بناؤه', 'تأويل سائغ')",
              "note": "full spoken explanation/ruling ONLY if stated by the teacher, else ''",
              "children": [
                {{"label": "sub-branch ONLY if spoken", "note": ""}}
              ]
            }}
          ]
        }},
        {{
          "type": "definition",
          "term": "exact term or principle being defined",
          "text": "exact explanation stated by the teacher"
        }},
        {{
          "type": "numbered",
          "heading": "optional short label ONLY if helpful (e.g., 'شروط التكفير وموانعه', 'المسائل', 'الأدلة'), else ''",
          "items": [
            "item 1 in exact spoken order",
            "item 2 in exact spoken order"
          ]
        }},
        {{
          "type": "evidence",
          "source_type": "quran | sunnah | ijma | scholar | poetry",
          "attribution": "e.g., 'قوله تعالى [سورة المائدة: 93]', 'الحديث الشريف', 'إجماع الصحابة', 'شيخ الإسلام ابن تيمية رحمه الله', 'ابن القيم رحمه الله في النونية'",
          "text": "exact verified Quranic verse, hadith, consensus, poetry, or scholar statement",
          "timestamp": "MM:SS"
        }},
        {{
          "type": "example",
          "label": "مثال",
          "text": "concrete example, historical case, or analogy stated by the teacher"
        }},
        {{
          "type": "chain",
          "steps": ["parent term", "morphological/logical step", "derived meaning"]
        }},
        {{
          "type": "comparison",
          "title": "optional short contrast title or ''",
          "columns": [
            {{"heading": "side A (e.g., المنصرف)", "items": ["example/ruling 1", "example/ruling 2"]}},
            {{"heading": "side B (e.g., غير المنصرف)", "items": ["example/ruling 1", "example/ruling 2"]}}
          ]
        }},
        {{
          "type": "annotation",
          "expression": "word or short phrase dissected by the teacher (e.g., 'زيدٌ')",
          "parts": [
            {{"label": "part 1 (e.g., ضمة للإعراب)", "detail": ""}},
            {{"label": "part 2 (e.g., ضمة للتنوين)", "detail": ""}}
          ]
        }},
        {{
          "type": "bullets",
          "heading": "optional short label or ''",
          "items": ["supporting point stated by the teacher"]
        }},
        {{
          "type": "paragraph",
          "text": "full, clear explanation preserving every nuance, exception, reasoning, and concrete example spoken by the teacher whenever it does not fit a tree/list/evidence block"
        }}
      ]
    }}
  ]
}}"""


def _strict_grounding_rules(style: str, pipeline: str = "cloud", has_rag: bool = False) -> str:
    extra_rule = (
        "- Do NOT generate abstract, subtitle, callout, or closing_summary. Keep revision_questions strictly tied to what the teacher taught.\n"
        if style == "revision"
        else "- Do NOT generate abstract, subtitle, callout, closing_summary, or invented revision_questions.\n"
    )
    if pipeline == "local" and settings.local_quran_verify:
        quran_mode_rule = (
            "DO NOT guess Surah names, ayah numbers, or verse words from memory — copy the verse faithfully from the transcript "
            "(without wrapping ﴿﴾ brackets); Tadween's offline Quran verifier will automatically substitute the exact verified mushaf text and Surah:Ayah reference."
        )
        scholar_mode_rule = (
            "DO NOT invent or alter scholar quotes from memory. Faithfully replicate what the teacher actually said "
            "(cleaning only obvious phonetic typos and spoken fillers, and separating poetry lines cleanly with \\n)."
        )
    else:
        quran_mode_rule = (
            "Identify the exact Quranic ayah referenced, write its exact verified Quranic wording (without wrapping ﴿﴾ brackets), "
            "and include the Surah name and ayah number in `attribution` when certain."
        )
        scholar_mode_rule = (
            "For classical scholar quotes or poetry: if 100% certain of the exact canonical wording from the book/poem, use the verified wording "
            "(separating poetry lines cleanly with \\n and removing spoken commentary like `يعني...` from inside the poem); "
            "otherwise faithfully replicate what the teacher said with fillers removed."
        )

    rag_rule = (
        "\n- REFERENCE BOOK EXCERPTS (RAG): Use the provided reference book excerpts ONLY to verify exact spelling of the matn, scholar names, "
        "book titles, hadiths, and technical terms that the teacher actually discussed in this transcript. "
        "NEVER import extra topics, rulings, or points from the reference book that the teacher did not teach in this lesson."
        if has_rag
        else ""
    )

    if pipeline == "local":
        return f"""STRICT RULES:
1. IGNORE ALL OFF-TOPIC CHATTER & LOGISTICS:
   - COMPLETELY SKIP any teacher-student conversation outside the actual lesson: scheduling, choosing future books (e.g., discussing what book to study next or whether the student studies with anyone else), page numbers, checking where the previous lesson stopped, mic checks, greetings, and closing prayers ("وتم الكتاب والحمد لله..."، "نسأل الله..."، "وإن أصبت فمن الله..."، "بارك الله فيك").
   - NEVER create a section or title from pre-lesson small talk! Start ONLY where the actual lesson content begins.
2. OPENING MATN & LESSON ROADMAP (WITHOUT DUPLICATING EXPLANATIONS):
   - If the lesson opens with reading the author's matn/text (`قال المصنف رحمه الله...` or poetry lines of the matn), preserve the matn wording ONCE at the start in an `evidence` block (`"source_type": "scholar"` or `"poetry"`, attribution e.g. `"المتن — قال المصنف رحمه الله"`). Do NOT duplicate the bare reading's proofs/definitions again—keep each explanation in its proper section.
   - If the teacher lists the lesson's issues/outline upfront (`وفي هذا الناقض/الباب عدة مسائل: أولاً... ثانياً...`), ALWAYS include a first section with `"kind": "roadmap"` (e.g., `"مسائل الدرس"` / `"مسائل الناقض"`) containing a `numbered` block of all enumerated items in order.
3. STRICT TREE RULES (NO POINTLESS OR EMPTY CHARTS):
   - ONLY use `tree` for a real classification with **2 or more substantive named branches** (e.g., `تعريف الطاغوت` -> `لغةً` / `شرعاً`, or `رؤوس الطواغيت الخمسة` naming all 5 heads).
   - NEVER create a 1-branch tree (e.g., `الطواغيت -> إبليس` or `الدليل -> قوله تعالى...`).
   - NEVER create empty placeholder branches like `الطاغوت الأول` / `الطاغوت الثاني` without naming the actual concept!
   - If a branch is named without a separate definition, leave `"note": ""` — never invent a definition.
4. Q&A (`qa`) DISCIPLINE:
   - Use `qa` ONLY for genuine opening review of a previous chapter OR an explicit scholarly objection and answer (`إشكال وجوابه`).
   - NEVER turn a verse or definition already shown above into a repetitive `س: ما الدليل؟ ج: قوله تعالى...` Q&A block!
5. CHRONOLOGICAL & COMPLETE (PROOFS, CONTRASTING EXAMPLES & BOOK CITATIONS):
   - Follow the exact sequence of the teacher's explanation. Create a new section for each major topic, issue, or rule.
   - Preserve EVERY contrasting example (e.g., natural vs. creed-based dislike), ALL enumerated proofs in dedicated `أدلة` sections, and EVERY spoken book/commentary citation (`الأذكار`, `دروس في شرح نواقض الإسلام`, etc.) inside the quote's `attribution` or a concise citation note.
6. QURANIC VERSES (`source_type: "quran"`):
   - Put each cited Quranic verse in its OWN `evidence` block (`"source_type": "quran"`, `"attribution": "قوله تعالى"`). {quran_mode_rule}
7. HADITH, IJMA & SCHOLAR QUOTES:
   - Keep `attribution` concise (including any book title the teacher named) and never repeat it inside `text`. {scholar_mode_rule}
8. VALID NON-EMPTY JSON:
   - Return ONLY a single valid JSON object with a non-empty `sections` array. Each `source_start`/`source_end`/`timestamp` must be a single `MM:SS` value (or `""`).{rag_rule}
{extra_rule}""".strip()

    return f"""STRICT SEQUENCE, VERIFICATION & VISUAL-NOTE RULES:
1. IGNORE ALL OFF-TOPIC CHATTER, LOGISTICS & CLOSING DUAS:
   - COMPLETELY SKIP any teacher-student discussion outside the actual lesson: scheduling, deciding what book to study next, checking whether the student studies elsewhere, page numbers, checking where the last class stopped, greetings, rhetorical fillers ("يا أخي"، "طيب"، "يعني"، "كيف يعني؟"، "فهو ماذا؟"، "صح؟"، "واضح؟"), and closing prayers ("وتم الكتاب والحمد لله..."، "نسأل الله..."، "وإن أصبت فمن الله..."، "سبحانك اللهم وبحمدك").
   - NEVER include pre-lesson logistics in the document title or as a section.
2. PROGRESSIVE MATN PRESERVATION, ROADMAP (`مسائل الدرس`) & NO REPETITION:
   - **Matn at Every Transition:** Whenever the student or teacher reads a matn passage aloud — whether at the start of the lesson OR at the start of each new condition/chapter (`الشرط الأول: الإسلام...`, `الثاني: العقل...`, `الثالث: التمييز...`) — include that matn passage verbatim at the top of its section as an `evidence` block (`"source_type": "scholar"` or `"poetry"`, e.g. `"attribution": "المتن — قال المصنف رحمه الله"`). Do NOT duplicate the bare reading's proofs/definitions separately—explain each part once in its chronological section.
   - **Upfront Roadmap (`kind: "roadmap"`):** Whenever the teacher enumerates the lesson's issues/agenda at the beginning (e.g., `وفي هذا الناقض/الباب عدة مسائل: أولاً... ثانياً...`), ALWAYS open with a dedicated `"kind": "roadmap"` section (e.g., `"مسائل الدرس"` or `"مسائل الناقض"`) containing a `numbered` block of every listed issue in exact spoken order (and include the opening Matn block right above or inside this opening section if read right before it).
   - Follow the exact chronological sequence of the teacher's explanation, creating a new section for every major topic, issue, or principle—do NOT merge distinct roadmap issues unless the teacher genuinely explains them as one unit.
3. STRICT TREE DISCIPLINE (NO EMPTY OR 1-BRANCH CHARTS):
   - Use `tree` ONLY when there are **2 or more substantive named branches** (e.g., `لغةً / شرعاً`, `أقسام التأويل`, `رؤوس الطواغيت الخمسة` naming all 5 heads).
   - NEVER create a 0-branch or 1-branch tree, and NEVER use empty ordinal placeholders like `الطاغوت الأول / الطاغوت الثاني` without naming what they actually are.
   - If the teacher names branches without defining them, set `"note": ""`.
4. Q&A (`qa`) DISCIPLINE:
   - Use `qa` ONLY for genuine opening review of a previous chapter OR an explicit `إشكال وجوابه` (objection & scholarly answer). Never add repetitive `س / ج` blocks that restate a verse or definition already displayed in the same section.
5. QURANIC EVIDENCE EXTRACTION (`source_type: "quran"`):
   - Place each cited Quranic verse in its OWN `evidence` block (`"source_type": "quran"`). NEVER bury a verse inside an `ijma`, `scholar`, or `paragraph` block.
   - When the teacher has a dedicated `أدلة` (proofs) section enumerating verses, include ALL verses the teacher lists there even if one was briefly alluded to earlier inside a scholar's quote. Outside dedicated `أدلة` sections, do not duplicate verses unnecessarily.
   - {quran_mode_rule}
   - Include ONLY verses the teacher actually cited — never add extra unmentioned verses.
6. SCHOLARLY STATEMENTS, BOOK CITATIONS, CONTRASTING EXAMPLES & POETRY (`source_type: "sunnah" | "ijma" | "scholar" | "poetry"`):
   - Include EVERY proof, hadith, companion consensus, scholar quote, poetry, and EVERY nuanced or contrasting example taught by the teacher (for instance, when a single example like `اللحية` is explained under both natural dislike and creed-based hatred, preserve both angles—do not drop nuanced distinctions).
   - **Preserve Spoken Book/Sharh Citations:** Whenever the teacher names a book, treatise, or commentary (`الأذكار للنووي`, `الوسيط للواحدي`, `دروس في شرح نواقض الإسلام للشيخ الفوزان`, etc.), keep that book title inside the quote's `attribution` (e.g., `"العلامة صالح الفوزان (دروس في شرح نواقض الإسلام)"`) or as a concise citation bullet/note (`"المرجع: ..."`). Never drop spoken source references.
   - Keep `attribution` clean and never repeat it word-for-word at the start of `text`. Strip closing lesson prayers if they follow a quote.
   - {scholar_mode_rule}
7. RECOGNIZE LESSON PATTERNS AUTOMATICALLY:
   - **Grammar (النحو):** `tree` for `لغةً / اصطلاحاً`, divisions, and `أخرج به`; `chain` (`↓`) for step-by-step derivations; `annotation` for word/vowel breakdowns; `comparison` for side-by-side contrasts.
   - **Aqidah / Fiqh (العقيدة والفقه):** `tree` for `لغةً / شرعاً` or multi-branch classifications; `definition` (`المصطلح: الشرح`) for single definitions; `"kind": "principle"` for `أصل / قاعدة`; `"kind": "masalah"` for sub-issues; `numbered` for enumerated proofs/conditions/heads.
8. EXHAUSTIVE ZERO-CONDENSATION SCRIBE MODE & STRICT ANTI-HALLUCINATION:
   - **Do NOT summarize or compress:** You are writing complete study notes (`تقييد علمي مستوعب`), NOT a short summary. Maintain identical exhaustive granularity from the first second of the transcript chunk to the very last second—NEVER skip or condense the final minutes.
   - **Capture Every Ruling, Exception, Example & Variant:**
     * Explicitly state EVERY general rule and EVERY exception (`استثناء`, e.g., that Islam/Aql/Tamyiz apply to all acts of worship, with ONLY Hajj & Umrah excepted from Tamyiz; never drop the rule that a cited hadith is proving!).
     * Preserve EVERY concrete example, hypothetical case, and vivid analogy spoken by the teacher (e.g., choking/fainting from late 'Asr past Maghrib or Fajr to Maghrib; throwing dust into the air; touching private parts; etc.) as `example` or bullet items.
     * Preserve EVERY textual variant (`وفي نسخة...`), EVERY scholarly *khilaf* (`ردة الصبي` — both the *marjuh* and *sawab* views, `المذهب` vs. `الراجح`), EVERY legal rationale (`التعليل`), EVERY named scholar/madhhab narration, and EVERY hadith/verse mentioned right up to the closing sentence.
   - **ZERO External Imports / Hallucinations:** NEVER add extra textbook conditions, extra signs (e.g., do NOT add extra signs of puberty or extra fiqh rulings from memory), or extra proofs that the teacher did NOT actually speak in this transcript.
   - When the teacher builds on conditions already covered in a prior lesson, explicitly note the prior conditions in 1 line so the numbering matches the Matn.
9. ZERO REDUNDANCY & CLEAN TIMESTAMPS:
   - Put each fact ONCE in its single best-fitting block (except when an opening Matn or dedicated `أدلة` section explicitly enumerates a proof).
   - Every `source_start`, `source_end`, and `timestamp` MUST be a single valid `MM:SS` or `HH:MM:SS` value from the transcript (never concatenated ranges). Use `""` if unknown.{rag_rule}
{extra_rule}""".strip()


_CLOSING_FILLER_RE = re.compile(
    r"^(?:طيب[\s،,.:؛!؟-]*)*"
    r"(?:نكتفي بهذا القدر|إن شاء الله نكمل|بارك الله فيك|جزاك الله خير|سبحانك اللهم وبحمدك|السلام عليكم|كيف يعني|واضح أخي|تمام\s*؟?|وإن أصبت فمن الله|وتم الكتاب والحمد لله)",
    flags=re.I,
)
_CLOSING_DUA_EMBEDDED_RE = re.compile(
    r"(?:[\s،,.:؛-]*(?:وتم الكتاب والحمد لله|ونسأل الله عز وجل|وأسأل الله العظيم|وإن أصبت فمن الله|وجزاك الله خيرا|وبارك الله فيك|نكتفي بهذا القدر|سبحانك اللهم وبحمدك))[\s\S]*$",
    flags=re.I,
)
_INLINE_FILLER_TAIL_RE = re.compile(
    r"(?:[\s،,.:؛-]+(?:فهو ماذا\s*؟|واضح(?: يا)? أخي\s*؟|صح\s*؟|تمام\s*؟|طيب\s*[.،]?))+\s*$",
    flags=re.I,
)
_RHETORICAL_ONLY_RE = re.compile(
    r"^(?:كيف يعني|ما الدليل على هذا|بخلاف ماذا|فهو ماذا|واضح أخي|تمام|طيب)[\s\u0600-\u06FF،,.:؛؟?!-]{0,90}[\?؟]$",
    flags=re.I,
)
_EMBEDDED_QURAN_RE = re.compile(
    r"(?P<prefix>.*?)(?:[\s،,.:؛-]+(?:استدلال[ااًً]*\s+ب|مستدل[ااًً]*\s+ب|بدليل\s+|ودليله\s+|ل))?[\s،,.:؛-]*قوله\s+تعالى\s*[:：]?\s*[«\"﴿]?(?P<verse>[^»\"﴾]{18,}?)[»\"﴾]?\.?\s*$",
    flags=re.S,
)
_ORDINAL_PLACEHOLDER_RE = re.compile(
    r"^(?:الطاغوت|الشرط|القسم|النوع|الركن|الدليل|القاعدة|المسألة|الفرع|الواجب|الأمر|النقطة)?\s*"
    r"(?:الأول|الاول|الثاني|الثالث|الرابع|الخامس|السادس|السابع|الثامن|التاسع|العاشر|\d+)$",
    flags=re.I,
)
_GENERIC_TREE_ROOTS = {
    "الفعل", "المقصد", "الدليل", "القول", "النص", "المثال", "الدرس", "المقدمة", "الآية", "الحديث",
}
_LOGISTICS_TITLE_RE = re.compile(
    r"^(?:مقدمة|تمهيد|مناقشة|اختيار موضوع الدراسة|البدء بدراسة|جدول الدروس|تنظيم الدراسة|ترتيب الدروس)$",
    flags=re.I,
)
_LOGISTICS_BODY_RE = re.compile(
    r"(?:مناقشة فكرة دراسة|تأكيد عدم الدراسة مع أحد|تدرس (?:مع أحد|أي شيء آخر)|نأخذ شيء معها آخر|اختيار موضوع الدراسة|نستهل الصفحة|توقفنا عند قوله|أخذنا هذا أخي)",
    flags=re.I,
)


def _clean_spoken_fillers(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    s = _CLOSING_DUA_EMBEDDED_RE.sub("", s).strip()
    s = _INLINE_FILLER_TAIL_RE.sub("", s).strip()
    s = re.sub(r"\s*،\s*صح\s*؟", ".", s)
    s = re.sub(r"\s*فهو ماذا\s*؟\s*", " ", s)
    s = re.sub(r"\s+([،؛:.؟!])", r"\1", s)
    return s.strip()


def _dedupe_attribution_prefix(attr: str, text: str) -> str:
    a = attr.strip().rstrip(":：")
    t = text.strip()
    if not a or not t:
        return t
    if t.startswith(a):
        rest = t[len(a):].lstrip(" :：،,-–—")
        if len(rest) >= 12:
            return rest
    return t


def _is_valid_tree(tree: dict[str, Any]) -> bool:
    """Reject empty, 1-branch, generic-root, verse-wrapper, or placeholder-only trees."""
    root = str(tree.get("root") or tree.get("title") or "").strip()
    if not root or len(root) < 3:
        return False
    if quran_verifier.normalize_arabic(root) in {quran_verifier.normalize_arabic(g) for g in _GENERIC_TREE_ROOTS}:
        return False

    branches = tree.get("branches")
    if not isinstance(branches, list):
        return False

    clean_branches: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    substantive_count = 0

    for br in branches:
        if isinstance(br, str):
            lbl, note, children = br.strip(), "", []
        elif isinstance(br, dict):
            lbl = str(br.get("label") or br.get("title") or br.get("name") or "").strip()
            note = str(br.get("note") or br.get("description") or "").strip()
            children = br.get("children") if isinstance(br.get("children"), list) else []
        else:
            continue

        if not lbl and not note:
            continue
        # Reject branches that are just a Quranic verse stuffed into a tree box
        if "قوله تعالى" in lbl or "سورة " in lbl:
            continue

        norm_lbl = quran_verifier.normalize_arabic(lbl)
        if norm_lbl and norm_lbl in seen_labels:
            continue
        if norm_lbl:
            seen_labels.add(norm_lbl)

        is_placeholder = bool(_ORDINAL_PLACEHOLDER_RE.match(lbl)) and not note and not children
        if not is_placeholder:
            substantive_count += 1

        clean_branches.append({"label": lbl, "note": note, "children": children})

    # Must have at least 2 distinct branches AND at least 2 substantive (non-placeholder) branches
    if len(clean_branches) < 2 or substantive_count < 2:
        return False

    tree["branches"] = clean_branches
    return True


def _is_offtopic_logistics_section(sec: dict[str, Any]) -> bool:
    """Detect sections that only capture pre-lesson book-planning/scheduling chatter."""
    title = str(sec.get("title") or "").strip()
    blocks = sec.get("blocks") if isinstance(sec.get("blocks"), list) else []
    if not blocks:
        return False
    # Never drop a section that has genuine proofs (Quran, hadith, ijma, scholar quotes)
    if any(isinstance(b, dict) and b.get("type") == "evidence" for b in blocks):
        return False
    # Only drop short sections (<= 3 blocks) with clear scheduling/logistics chatter
    if len(blocks) > 3:
        return False
    all_text = " ".join(
        str(b.get("text") or "") + " " + str(b.get("term") or "") + " " + " ".join(str(x) for x in (b.get("items") or []))
        for b in blocks
        if isinstance(b, dict)
    ).strip()
    if _LOGISTICS_BODY_RE.search(all_text):
        return True
    if _LOGISTICS_TITLE_RE.match(title) and ("دراسة" in all_text or "كتاب" in all_text) and len(all_text) < 260:
        return True
    return False


def _norm_dedupe_key(text: str) -> str:
    return quran_verifier.normalize_arabic(text)


def _is_near_duplicate(norm_text: str, seen_norms: list[str], *, threshold: float = 0.91) -> bool:
    if not norm_text or len(norm_text) < 18:
        return False
    for prev in seen_norms:
        if norm_text == prev:
            return True
        if len(norm_text) >= 36 and len(prev) >= 36:
            # Only treat substring containment as duplicate when lengths are nearly identical (prevents dropping short clarifying rulings)
            if abs(len(norm_text) - len(prev)) <= max(len(norm_text), len(prev)) * 0.22:
                if norm_text in prev or prev in norm_text:
                    return True
                if SequenceMatcher(None, norm_text, prev).ratio() >= threshold:
                    return True
    return False


def _postprocess_structured_notes(data: dict[str, Any]) -> dict[str, Any]:
    """Deterministic cleanup safety net, tree validator, offline Quran verifier & cross-doc deduplicator."""
    if not isinstance(data, dict):
        return data
    sections = data.get("sections")
    if not isinstance(sections, list):
        return data

    # Pass 1: Clean fillers, extract embedded Quran verses, validate trees, drop off-topic logistics
    cleaned_sections: list[dict[str, Any]] = []
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        sec_copy = dict(sec)
        blocks = sec_copy.get("blocks")
        if not isinstance(blocks, list):
            cleaned_sections.append(sec_copy)
            continue

        new_blocks: list[dict[str, Any]] = []
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            b = dict(blk)
            btype = str(b.get("type") or "").strip().lower()

            if btype == "tree":
                if _is_valid_tree(b):
                    new_blocks.append(b)
                continue

            if btype == "paragraph":
                txt = _clean_spoken_fillers(str(b.get("text") or ""))
                if not txt or _CLOSING_FILLER_RE.search(txt) or _RHETORICAL_ONLY_RE.match(txt) or _LOGISTICS_BODY_RE.search(txt):
                    continue
                b["text"] = txt
                new_blocks.append(b)
                continue

            if btype == "definition":
                term = str(b.get("term") or "").strip().rstrip(":：")
                txt = _clean_spoken_fillers(str(b.get("text") or b.get("definition") or ""))
                if not term and not txt:
                    continue
                if term and txt.startswith(f"{term}:"):
                    txt = txt[len(term) + 1:].strip()
                b["term"] = term
                b["text"] = txt
                new_blocks.append(b)
                continue

            if btype == "example":
                txt = _clean_spoken_fillers(str(b.get("text") or ""))
                if not txt or _CLOSING_FILLER_RE.search(txt) or _LOGISTICS_BODY_RE.search(txt):
                    continue
                b["text"] = txt
                new_blocks.append(b)
                continue

            if btype == "evidence":
                st = str(b.get("source_type") or b.get("kind") or "scholar").strip().lower()
                attr = str(b.get("attribution") or b.get("speaker") or "").strip().rstrip(":：")
                txt = _clean_spoken_fillers(str(b.get("text") or ""))
                if not txt or _CLOSING_FILLER_RE.search(txt):
                    continue

                if st == "ijma" and len(attr) > 36 and "إجماع" in attr:
                    attr = "إجماع الصحابة" if "الصحابة" in attr else "الإجماع"
                txt = _dedupe_attribution_prefix(attr, txt)

                extracted_quran: dict[str, Any] | None = None
                if st != "quran":
                    m = _EMBEDDED_QURAN_RE.match(txt)
                    if m:
                        prefix = re.sub(r"[\s،,.:؛-]+(?:استدلال[ااًً]*|مستدل[ااًً]*|بدليل|ودليله)?(?:\s+ب)?$", "", m.group("prefix")).strip(" ،,.:؛-")
                        verse = m.group("verse").strip(" ،,.:؛-﴿﴾«»\"'")
                        if len(verse) >= 18:
                            txt = f"{prefix}." if prefix else ""
                            extracted_quran = {
                                "type": "evidence",
                                "source_type": "quran",
                                "attribution": "قوله تعالى",
                                "text": verse,
                                "timestamp": str(b.get("timestamp") or ""),
                            }

                if txt:
                    b["source_type"] = st
                    b["attribution"] = attr
                    b["text"] = txt
                    new_blocks.append(b)
                if extracted_quran:
                    new_blocks.append(extracted_quran)
                continue

            if btype in {"numbered", "bullets"}:
                items = b.get("items") if isinstance(b.get("items"), list) else []
                clean_items = [
                    _clean_spoken_fillers(str(x))
                    for x in items
                    if str(x).strip() and not _CLOSING_FILLER_RE.search(str(x).strip())
                ]
                if not clean_items:
                    continue
                b["items"] = clean_items
                new_blocks.append(b)
                continue

            if btype == "qa":
                items = b.get("items") if isinstance(b.get("items"), list) else []
                clean_qa = []
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    q = _clean_spoken_fillers(str(it.get("question") or ""))
                    a = _clean_spoken_fillers(str(it.get("answer") or ""))
                    if q or a:
                        clean_qa.append({"question": q, "answer": a})
                if not clean_qa:
                    continue
                b["items"] = clean_qa
                new_blocks.append(b)
                continue

            new_blocks.append(b)

        if new_blocks:
            sec_copy["blocks"] = new_blocks
            if not _is_offtopic_logistics_section(sec_copy):
                cleaned_sections.append(sec_copy)

    if cleaned_sections:
        data["sections"] = cleaned_sections

    # Pass 2: Offline Quran verification (normalizes every ayah & adds Surah:Ayah BEFORE deduplication!)
    if settings.local_quran_verify:
        data = quran_verifier.verify_structured_notes(data)

    # Pass 3: Cross-document deduplication (Quran verses, duplicate trees, redundant Q&As, duplicate quotes/defs)
    sections_after_quran = data.get("sections") or []
    seen_quran_keys: set[str] = set()
    seen_tree_sigs: set[str] = set()
    seen_body_norms: list[str] = []
    deduped_sections: list[dict[str, Any]] = []

    for sec in sections_after_quran:
        if not isinstance(sec, dict):
            continue
        blocks = sec.get("blocks")
        if not isinstance(blocks, list):
            deduped_sections.append(sec)
            continue

        # Collect section's verified Quran & definition norms so redundant Q&As inside the same section can be dropped
        sec_non_qa_norms: list[str] = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            bt = str(b.get("type") or "").lower()
            if bt in {"evidence", "definition", "paragraph"}:
                nk = _norm_dedupe_key(str(b.get("text") or ""))
                if nk:
                    sec_non_qa_norms.append(nk)

        sec_title_norm = quran_verifier.normalize_arabic(str(sec.get("title") or ""))
        sec_kind_l = str(sec.get("kind") or "").strip().lower()
        is_collected_proofs_sec = bool(
            re.match(r"^(?:ادله|الادله|شواهد|الشواهد)\b", sec_title_norm)
        )
        is_opening_matn_sec = sec_kind_l == "roadmap" or bool(
            re.match(r"^(?:المتن|نص المتن|متن)\b", sec_title_norm)
        )
        sec_seen_quran: set[str] = set()

        kept_blocks: list[dict[str, Any]] = []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            bt = str(b.get("type") or "").lower()

            # 3a. Deduplicate Quranic verses (always within a section; across sections except dedicated `أدلة` summaries)
            if bt == "evidence" and str(b.get("source_type") or "").lower() == "quran":
                q_key = _norm_dedupe_key(str(b.get("text") or ""))
                if q_key and q_key in sec_seen_quran:
                    continue
                if q_key and not is_collected_proofs_sec and q_key in seen_quran_keys:
                    continue
                if q_key:
                    sec_seen_quran.add(q_key)
                    if not is_opening_matn_sec:
                        seen_quran_keys.add(q_key)
                kept_blocks.append(b)
                continue

            # 3b. Deduplicate identical trees across the document
            if bt == "tree":
                root_n = _norm_dedupe_key(str(b.get("root") or ""))
                br_n = "|".join(
                    sorted(_norm_dedupe_key(str(x.get("label") or "")) for x in (b.get("branches") or []) if isinstance(x, dict))
                )
                sig = f"{root_n}::{br_n}"
                if sig in seen_tree_sigs:
                    continue
                seen_tree_sigs.add(sig)
                kept_blocks.append(b)
                continue

            # 3c. Drop repetitive Q&A items whose answer just repeats an ayah/evidence already shown
            if bt == "qa":
                kept_qa_items = []
                for it in b.get("items") or []:
                    if not isinstance(it, dict):
                        continue
                    ans_norm = _norm_dedupe_key(str(it.get("answer") or ""))
                    q_norm = _norm_dedupe_key(str(it.get("question") or ""))
                    is_daleel_repeat = (
                        ("الدليل" in str(it.get("question") or "") or "دليل" in str(it.get("question") or ""))
                        and (
                            "قوله تعالي" in ans_norm
                            or any(ans_norm and (ans_norm in s or s in ans_norm) for s in sec_non_qa_norms if len(s) >= 20)
                            or any(ans_norm and (ans_norm in qk or qk in ans_norm) for qk in seen_quran_keys if len(qk) >= 20)
                        )
                    )
                    if is_daleel_repeat:
                        continue
                    if ans_norm and _is_near_duplicate(ans_norm, seen_body_norms, threshold=0.90):
                        continue
                    kept_qa_items.append(it)
                    if ans_norm:
                        seen_body_norms.append(ans_norm)
                if kept_qa_items:
                    b["items"] = kept_qa_items
                    kept_blocks.append(b)
                continue

            # 3d. Deduplicate near-identical definitions, non-Quran quotes, examples, paragraphs
            if bt in {"definition", "evidence", "example", "paragraph"}:
                text_norm = _norm_dedupe_key(str(b.get("text") or ""))
                if bt == "definition":
                    full_norm = _norm_dedupe_key(f"{b.get('term', '')} {b.get('text', '')}")
                else:
                    full_norm = text_norm
                if full_norm and _is_near_duplicate(full_norm, seen_body_norms, threshold=0.92):
                    continue
                if full_norm:
                    seen_body_norms.append(full_norm)
                kept_blocks.append(b)
                continue

            kept_blocks.append(b)

        if kept_blocks:
            sec["blocks"] = kept_blocks
            deduped_sections.append(sec)

    if deduped_sections:
        data["sections"] = deduped_sections
    return data


def _generate_structured_json(
    *,
    pipeline: str,
    prompt: str,
    project_id: str,
    operation: str,
    fallback_title: str,
    on_stream_progress: Callable[[int, float], None] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Generate & normalize structured JSON with automatic non-strict retry if local JSON mode returns empty `{}`."""
    raw = _generate(
        pipeline,
        prompt,
        project_id,
        operation,
        json_mode=True,
        on_stream_progress=on_stream_progress,
    )
    parsed = _normalize_structured_payload(_json_from_text(raw), fallback_title=fallback_title)
    count = _count_content_blocks(parsed)

    # Cohere command-r7b-arabic & small local models occasionally return `{}` or wrong schema under strict format="json"
    if count == 0 and pipeline == "local":
        print(
            f"[Tadween Notes] {operation}: json_mode returned 0 usable blocks (raw[:160]={raw[:160]!r}); retrying without strict format...",
            flush=True,
        )
        raw2 = _generate(pipeline, prompt, project_id, f"{operation}_retry", json_mode=False)
        parsed2 = _normalize_structured_payload(_json_from_text(raw2), fallback_title=fallback_title)
        if _count_content_blocks(parsed2) > 0:
            return parsed2, raw2
        return parsed2 or parsed, raw2 or raw

    return parsed, raw


def _refine_local_structured_notes(
    draft: dict[str, Any],
    *,
    source_text: str,
    project_id: str,
    profile: dict[str, Any],
    style: str,
    callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Optional second-pass audit for local models — skipped automatically if payload would crowd num_ctx."""
    draft_json = json.dumps(draft, ensure_ascii=False)
    # Guard against overflowing 8192 context window (Arabic ~2.2 chars/token + prompt overhead)
    if len(source_text) + len(draft_json) > 7600:
        print(
            f"[Tadween Notes] Skipping local refine pass to stay safely inside num_ctx (combined={len(source_text) + len(draft_json)} chars).",
            flush=True,
        )
        return draft

    if callback:
        stage = "تدقيق وتحسين الملاحظات" if profile["lang"] == "ar" else "Auditing & refining notes"
        message = "فحص التقسيمات والآيات القرآنية والنقولات مقابل التفريغ" if profile["lang"] == "ar" else "Verifying sections, Quranic verses, and quotes against transcript"
        callback(0.68, stage, message)

    schema_prompt = _build_document_schema_prompt(profile, style, compact=True)
    prompt = f"""
Audit and improve the DRAFT JSON study notes against the ORIGINAL TRANSCRIPT.
Mandatory checks:
1. Split merged sections if multiple topics/rules were lumped into 1 section.
2. Restore any omitted proofs, hadiths, companion consensus, scholar quotes, or examples from the transcript.
3. Isolate every Quranic verse into its own `evidence` block (`"source_type": "quran"`, `"attribution": "قوله تعالى"`). Do NOT guess Surah numbers from memory.
4. Clear any invented `note` inside `tree` branches if not spoken in the transcript.
5. Remove all greetings, fillers, and closing farewells.

SCHEMA:
{schema_prompt}

TRANSCRIPT:
{source_text}

DRAFT JSON:
{draft_json}

Return ONLY the improved valid JSON object.
""".strip()

    try:
        refined, _ = _generate_structured_json(
            pipeline="local",
            prompt=prompt,
            project_id=project_id,
            operation="notes_local_refine",
            fallback_title=str(draft.get("title") or ""),
        )
        if refined and _count_content_blocks(refined) >= max(1, int(_count_content_blocks(draft) * 0.75)):
            refined.setdefault("document_language", draft.get("document_language", profile["lang"]))
            refined.setdefault("document_direction", draft.get("document_direction", profile["dir"]))
            print(
                f"[Tadween Notes] Local refine pass succeeded: {len(draft.get('sections') or [])} -> {len(refined['sections'])} sections",
                flush=True,
            )
            return refined
    except Exception as exc:
        print(f"[Tadween Notes] Local refine pass skipped (keeping draft): {exc}", flush=True)
    return draft


def summarize_group(
    group: list[dict[str, Any]],
    *,
    project_id: str,
    pipeline: str,
    style: str,
    index: int,
    total: int,
    source_language: str,
    output_language: str,
    previous_heading: str = "",
    on_stream_progress: Callable[[int, float], None] | None = None,
) -> dict[str, Any]:
    """Faithfully extract chronological structured blocks from one transcript chunk."""
    source = _transcript_text(group)
    profile = output_profile(output_language, source_language)
    guidance = STYLE_GUIDANCE.get(style, STYLE_GUIDANCE["detailed"])["ar" if profile["lang"] == "ar" else "en"]
    schema_prompt = _build_document_schema_prompt(profile, style, compact=(pipeline == "local"))
    rag_max_chars = 1400 if pipeline == "local" else 3600
    rag_context = rag_service.retrieve_context(project_id, source, top_k=3, max_chars=rag_max_chars)
    rules = _strict_grounding_rules(style, pipeline=pipeline, has_rag=bool(rag_context))
    continuity = (
        f"\nPrevious part ended with section: {previous_heading} (continue naturally from the next point without repeating it).\n"
        if previous_heading
        else ""
    )
    rag_section = (
        f"\n\nREFERENCE BOOK EXCERPTS (GROUND TRUTH FOR SPELLING, MATN & QUOTES — DO NOT ADD UNMENTIONED TOPICS):\n{rag_context}"
        if rag_context
        else ""
    )
    prompt = f"""
You are Tadween's exhaustive, source-faithful Arabic & bilingual scholarly scribe (مقيّد علمي مستوعب).
Convert part {index} of {total} of the transcript below into comprehensive, chronological schematic study notes (مشجّرات / تدوين علمي) capturing EVERY single point, matn quote, ruling, exception, khilaf, proof, scholar citation, and concrete example spoken in this part—do NOT condense or summarize away details, and NEVER import outside information not spoken by the teacher.

Source language: {source_language_description(source_language)}
Output profile: {profile['name']}
Output instruction: {profile['instruction']}
Style requirement: {guidance}{continuity}

Return ONLY valid JSON matching this schema:
{schema_prompt}

{rules}{rag_section}

TRANSCRIPT (Part {index} of {total}):
{source}
""".strip()
    fallback_title = f"{profile['labels']['section']} {index}"
    data, raw = _generate_structured_json(
        pipeline=pipeline,
        prompt=prompt,
        project_id=project_id,
        operation=f"notes_section_{index}",
        fallback_title=fallback_title,
        on_stream_progress=on_stream_progress,
    )
    if data and _count_content_blocks(data) > 0:
        print(
            f"[Tadween Notes] Part {index}/{total}: {len(data.get('sections') or [])} sections, {_count_content_blocks(data)} blocks",
            flush=True,
        )
        return data

    # Fallback: if model returned plain prose instead of JSON, keep it cleanly rather than returning blank
    plain_fallback = re.sub(r"<think>[\s\S]*?</think>", "", str(raw or ""), flags=re.I).strip()
    if plain_fallback and not (plain_fallback.startswith("{") and len(plain_fallback) < 25):
        print(f"[Tadween Notes] Part {index}/{total}: fell back to prose paragraph ({len(plain_fallback)} chars)", flush=True)
        return {
            "title": fallback_title,
            "sections": [
                {
                    "kind": "topic",
                    "title": fallback_title,
                    "source_start": _timestamp(float(group[0].get("start_seconds", group[0].get("start", 0)) or 0)),
                    "source_end": _timestamp(float(group[-1].get("end_seconds", group[-1].get("end", 0)) or 0)),
                    "blocks": [{"type": "paragraph", "text": plain_fallback}],
                }
            ],
        }

    print(f"[Tadween Notes] Part {index}/{total}: model returned empty output (raw={raw!r})", flush=True)
    return {"title": fallback_title, "sections": []}


def _synthesize_title_from_headings(
    headings: list[str],
    *,
    project_id: str,
    project_title: str,
    profile: dict[str, Any],
    pipeline: str = "local",
) -> str:
    """Tiny ~150-token call to pick a clean overall lecture title from extracted section headings."""
    clean_headings = [h.strip() for h in headings if h and h.strip()][:20]
    if not clean_headings:
        return project_title or profile["labels"]["untitled"]
    if len(clean_headings) == 1:
        return clean_headings[0]
    prompt = (
        f"Give one concise, accurate study-note title in {profile['name']} summarizing these sequential lecture sections.\n"
        'Return ONLY JSON: {"title": "..."}\n'
        "Sections:\n- " + "\n- ".join(clean_headings)
    )
    try:
        raw = _generate(
            pipeline,
            prompt,
            project_id,
            "notes_title",
            edit=True,
            json_mode=True,
        )
        parsed = _json_from_text(raw)
        t = str((parsed or {}).get("title") or "").strip()
        if t and len(t) <= 120:
            return t
    except Exception:
        pass
    return project_title if (project_title and project_title.lower() not in {"test", "teset", "untitled"}) else clean_headings[0]


def _merge_local_parts(
    part_docs: list[dict[str, Any]],
    *,
    project_id: str,
    project_title: str,
    profile: dict[str, Any],
    compute_title: bool = True,
) -> dict[str, Any]:
    """Deterministically concatenate chronologically extracted local parts without overflowing num_ctx."""
    merged_sections: list[dict[str, Any]] = []
    lesson_label = ""
    candidate_titles: list[str] = []
    revision_questions: list[str] = []

    for doc in part_docs:
        if not isinstance(doc, dict):
            continue
        if not lesson_label and str(doc.get("lesson_label") or "").strip():
            lesson_label = str(doc["lesson_label"]).strip()
        doc_title = str(doc.get("title") or "").strip()
        if doc_title and not doc_title.startswith(profile["labels"]["section"]):
            candidate_titles.append(doc_title)
        for q in doc.get("revision_questions") or []:
            qs = str(q).strip()
            if qs and qs not in revision_questions:
                revision_questions.append(qs)
        for sec in doc.get("sections") or []:
            if not isinstance(sec, dict):
                continue
            # If consecutive sections have the exact same normalized title, merge their blocks cleanly
            sec_title = str(sec.get("title") or "").strip()
            if (
                merged_sections
                and sec_title
                and sec_title == str(merged_sections[-1].get("title") or "").strip()
                and isinstance(merged_sections[-1].get("blocks"), list)
                and isinstance(sec.get("blocks"), list)
            ):
                merged_sections[-1]["blocks"].extend(sec["blocks"])
                if sec.get("source_end"):
                    merged_sections[-1]["source_end"] = sec["source_end"]
            else:
                merged_sections.append(sec)

    headings = [str(s.get("title") or "").strip() for s in merged_sections if s.get("title")]
    final_title = (
        _synthesize_title_from_headings(
            headings or candidate_titles,
            project_id=project_id,
            project_title=project_title,
            profile=profile,
        )
        if compute_title
        else (project_title or (headings[0] if headings else profile["labels"]["untitled"]))
    )
    out: dict[str, Any] = {
        "document_language": profile["lang"],
        "document_direction": profile["dir"],
        "lesson_label": lesson_label,
        "title": final_title,
        "sections": merged_sections,
    }
    if revision_questions:
        out["revision_questions"] = revision_questions[:20]
    return out


def synthesize_notes(
    segments: list[dict[str, Any]],
    *,
    project_id: str,
    pipeline: str,
    style: str,
    project_title: str,
    source_language: str = "ar",
    output_language: str = "ar",
    callback: ProgressCallback | None = None,
    on_partial: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if not segments:
        raise RuntimeError("There is no extracted text to convert into notes yet.")
    profile = output_profile(output_language, source_language)
    chunk_limit = settings.local_notes_chunk_chars if pipeline == "local" else settings.notes_chunk_chars
    groups = split_transcript(segments, max_chars=chunk_limit)
    guidance = STYLE_GUIDANCE.get(style, STYLE_GUIDANCE["detailed"])["ar" if profile["lang"] == "ar" else "en"]
    schema_prompt = _build_document_schema_prompt(profile, style, compact=(pipeline == "local"))
    rules = _strict_grounding_rules(style, pipeline=pipeline)

    print(
        f"[Tadween Notes] Starting {pipeline} synthesis: {len(segments)} segments -> {len(groups)} chunk(s) (limit={chunk_limit} chars)",
        flush=True,
    )

    # Single-pass direct structuring when the transcript fits comfortably in one chunk
    if len(groups) == 1:
        if callback:
            stage = "صياغة الملاحظات" if profile["lang"] == "ar" else "Structuring lecture notes"
            message = "تنظيم الدرس بأسلوب المشجّرات وفق التسلسل الزمني للتفريغ" if profile["lang"] == "ar" else "Organizing lecture faithfully in exact transcript sequence"
            callback(0.35, stage, message)

        source = _transcript_text(groups[0])
        rag_max_chars = 1600 if pipeline == "local" else 4200
        rag_context = rag_service.retrieve_context(project_id, source, top_k=4, max_chars=rag_max_chars)
        single_rules = _strict_grounding_rules(style, pipeline=pipeline, has_rag=bool(rag_context))
        rag_section = (
            f"\n\nREFERENCE BOOK EXCERPTS (GROUND TRUTH FOR SPELLING, MATN & QUOTES — DO NOT ADD UNMENTIONED TOPICS):\n{rag_context}"
            if rag_context
            else ""
        )
        prompt = f"""
You are Tadween's exhaustive, source-faithful Arabic & bilingual scholarly scribe (مقيّد علمي مستوعب).
Convert the raw transcript below into comprehensive, textbook-style study notes modeled after traditional Arabic schematic notebooks (مشجّرات / تدوين علمي) — thorough, strictly chronological, preserving EVERY single ruling, matn quote, exception, khilaf, proof, and concrete example without condensing, and 100% locked to what the teacher actually taught (zero outside additions).

Project title hint: {project_title}
Source language profile: {source_language_description(source_language)}.
Output profile: {profile['name']}.
Output instruction: {profile['instruction']}
Document style: {guidance}

Return ONLY valid JSON using these exact English JSON keys (write all text values in the requested output language):
{schema_prompt}

{single_rules}{rag_section}

TRANSCRIPT:
{source}
""".strip()
        def _on_cloud_stream(chars_so_far: int, elapsed_s: float) -> None:
            if not callback:
                return
            # Smoothly advance progress bar from 36% -> 88% as Gemini streams tokens
            est_target = max(6000.0, len(source) * 1.1)
            frac = min(1.0, chars_so_far / est_target)
            pct = 0.36 + 0.52 * frac
            st = "صياغة الملاحظات" if profile["lang"] == "ar" else "Structuring lecture notes"
            msg = (
                f"استقبال الملاحظات… {chars_so_far:,} حرف ({int(elapsed_s)} ث)"
                if profile["lang"] == "ar"
                else f"Streaming notes… {chars_so_far:,} chars ({int(elapsed_s)}s)"
            )
            callback(pct, st, msg)

        result, raw = _generate_structured_json(
            pipeline=pipeline,
            prompt=prompt,
            project_id=project_id,
            operation="notes_synthesis",
            fallback_title=project_title,
            on_stream_progress=_on_cloud_stream if pipeline == "cloud" else None,
        )
        if result is None or _count_content_blocks(result) == 0:
            plain_fallback = re.sub(r"<think>[\s\S]*?</think>", "", str(raw or ""), flags=re.I).strip()
            if plain_fallback and not (plain_fallback.startswith("{") and len(plain_fallback) < 25):
                result = {
                    "document_language": profile["lang"],
                    "document_direction": profile["dir"],
                    "lesson_label": "",
                    "title": project_title,
                    "sections": [
                        {
                            "kind": "topic",
                            "title": project_title,
                            "source_start": _timestamp(float(groups[0][0].get("start_seconds", groups[0][0].get("start", 0)) or 0)),
                            "source_end": _timestamp(float(groups[0][-1].get("end_seconds", groups[0][-1].get("end", 0)) or 0)),
                            "blocks": [{"type": "paragraph", "text": plain_fallback}],
                        }
                    ],
                }
            else:
                raise RuntimeError(
                    "The notes model returned an empty document. Try regenerating or check Ollama logs in Terminal."
                )

        result.setdefault("document_language", profile["lang"])
        result.setdefault("document_direction", profile["dir"])
        if pipeline == "local" and settings.local_refine_notes:
            result = _refine_local_structured_notes(
                result,
                source_text=source,
                project_id=project_id,
                profile=profile,
                style=style,
                callback=callback,
            )
        final_doc = _postprocess_structured_notes(result)
        if _count_content_blocks(final_doc) == 0:
            raise RuntimeError("No structured notes could be extracted from the model response.")
        return final_doc

    # Multi-part recordings: extract each part faithfully in chronological order
    # Cloud pipeline runs chunks concurrently (pure remote network I/O = 0% local Mac heat, ~2.5x faster);
    # Local pipeline runs strictly sequentially so Ollama never spikes CPU/GPU thermals.
    cloud_parallel = pipeline == "cloud" and int(settings.cloud_chunk_concurrency or 1) > 1 and len(groups) > 1

    if cloud_parallel:
        workers = min(int(settings.cloud_chunk_concurrency), len(groups))
        print(
            f"[Tadween Notes] Cloud parallel chunk mode: {len(groups)} chunks across {workers} concurrent requests",
            flush=True,
        )
        part_docs_opt: list[dict[str, Any] | None] = [None] * len(groups)
        chunk_fracs = [0.0] * len(groups)
        completed_parts = 0
        progress_lock = threading.Lock()
        last_cb_ts = 0.0

        if callback:
            stage = "بناء أقسام الملاحظات" if profile["lang"] == "ar" else "Extracting lecture sections"
            message = (
                f"معالجة {len(groups)} أجزاء بالتوازي عبر السحابة…"
                if profile["lang"] == "ar"
                else f"Processing {len(groups)} parts in parallel in the cloud…"
            )
            callback(0.10, stage, message)

        def _emit_parallel_progress(*, force: bool = False) -> None:
            nonlocal last_cb_ts
            if not callback:
                return
            now = time.monotonic()
            if not force and (now - last_cb_ts) < 0.8:
                return
            last_cb_ts = now
            avg = sum(chunk_fracs) / max(1, len(groups))
            pct = 0.08 + 0.78 * min(1.0, avg)
            st = "بناء أقسام الملاحظات" if profile["lang"] == "ar" else "Extracting lecture sections"
            msg = (
                f"اكتمال {completed_parts} من {len(groups)} أجزاء بالتوازي…"
                if profile["lang"] == "ar"
                else f"Completed {completed_parts} of {len(groups)} parts in parallel…"
            )
            callback(pct, st, msg)

        def _run_chunk(idx_1based: int, grp: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
            clen = max(3000.0, float(sum(len(str(s.get("text") or "")) for s in grp)))

            def _on_c_stream(chars_so_far: int, _elapsed_s: float) -> None:
                with progress_lock:
                    chunk_fracs[idx_1based - 1] = min(0.95, chars_so_far / max(3000.0, clen * 1.1))
                    _emit_parallel_progress(force=False)

            doc_part = summarize_group(
                grp,
                project_id=project_id,
                pipeline=pipeline,
                style=style,
                index=idx_1based,
                total=len(groups),
                source_language=source_language,
                output_language=output_language,
                previous_heading="",
                on_stream_progress=_on_c_stream,
            )
            return idx_1based, doc_part

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tadween-chunk") as pool:
            futs = [pool.submit(_run_chunk, idx, grp) for idx, grp in enumerate(groups, start=1)]
            for fut in as_completed(futs):
                idx_1based, part = fut.result()
                with progress_lock:
                    part_docs_opt[idx_1based - 1] = part
                    chunk_fracs[idx_1based - 1] = 1.0
                    completed_parts += 1
                    _emit_parallel_progress(force=True)
                    if on_partial and _count_content_blocks(part) > 0:
                        try:
                            ready_docs = [d for d in part_docs_opt if isinstance(d, dict)]
                            partial_sections = [
                                s for d in ready_docs for s in (d.get("sections") or []) if isinstance(s, dict)
                            ]
                            if partial_sections:
                                first_title = str((part_docs_opt[0] or {}).get("title") or "").strip()
                                partial_doc = _postprocess_structured_notes(
                                    {
                                        "document_language": profile["lang"],
                                        "document_direction": profile["dir"],
                                        "lesson_label": str((part_docs_opt[0] or {}).get("lesson_label") or ""),
                                        "title": first_title or project_title,
                                        "sections": partial_sections,
                                    }
                                )
                                on_partial(partial_doc)
                        except Exception as exc:
                            print(f"[Tadween Notes] Partial flush skipped after parallel part {idx_1based}/{len(groups)}: {exc}", flush=True)

        part_docs = [d for d in part_docs_opt if isinstance(d, dict)]
    else:
        part_docs = []
        last_heading = ""
        for index, group in enumerate(groups, start=1):
            if callback:
                stage = "بناء أقسام الملاحظات" if profile["lang"] == "ar" else "Extracting lecture sections"
                message = f"تنظيم الجزء {index} من {len(groups)}" if profile["lang"] == "ar" else f"Structuring source part {index} of {len(groups)}"
                callback(0.08 + 0.72 * (index - 1) / max(1, len(groups)), stage, message)
            chunk_src_len = max(3000.0, float(sum(len(str(s.get("text") or "")) for s in group)))
            base_pct = 0.08 + 0.78 * (index - 1) / max(1, len(groups))
            span_pct = 0.78 / max(1, len(groups))

            def _on_part_stream(chars_so_far: int, elapsed_s: float, _idx: int = index, _base: float = base_pct, _span: float = span_pct, _clen: float = chunk_src_len) -> None:
                if not callback:
                    return
                frac = min(0.95, chars_so_far / max(3000.0, _clen * 1.1))
                st = "بناء أقسام الملاحظات" if profile["lang"] == "ar" else "Extracting lecture sections"
                msg = (
                    f"الجزء {_idx} من {len(groups)}… {chars_so_far:,} حرف ({int(elapsed_s)} ث)"
                    if profile["lang"] == "ar"
                    else f"Part {_idx} of {len(groups)}… {chars_so_far:,} chars ({int(elapsed_s)}s)"
                )
                callback(_base + _span * frac, st, msg)

            part = summarize_group(
                group,
                project_id=project_id,
                pipeline=pipeline,
                style=style,
                index=index,
                total=len(groups),
                source_language=source_language,
                output_language=output_language,
                previous_heading=last_heading,
                on_stream_progress=_on_part_stream if pipeline == "cloud" else None,
            )
            part_docs.append(part)
            secs = part.get("sections") or []
            if secs and isinstance(secs[-1], dict) and secs[-1].get("title"):
                last_heading = str(secs[-1]["title"]).strip()
            if on_partial and _count_content_blocks(part) > 0:
                try:
                    partial_sections = [
                        s for d in part_docs for s in (d.get("sections") or []) if isinstance(s, dict)
                    ]
                    if partial_sections:
                        partial_title = (
                            str(part_docs[0].get("title") or "").strip()
                            if part_docs and str(part_docs[0].get("title") or "").strip()
                            else project_title
                        )
                        partial_doc = _postprocess_structured_notes(
                            {
                                "document_language": profile["lang"],
                                "document_direction": profile["dir"],
                                "lesson_label": str(part_docs[0].get("lesson_label") or "") if part_docs else "",
                                "title": partial_title,
                                "sections": partial_sections,
                            }
                        )
                        on_partial(partial_doc)
                except Exception as exc:
                    print(f"[Tadween Notes] Partial flush skipped after part {index}/{len(groups)}: {exc}", flush=True)

    # Deterministic lossless merge for BOTH local and cloud pipelines:
    # Concatenates every chunk's extracted sections in exact order WITHOUT a re-summarizing LLM merge pass!
    if callback:
        stage = "توحيد الوثيقة" if profile["lang"] == "ar" else "Unifying sections"
        message = "دمج الأجزاء دون اختصار والتحقق من الآيات القرآنية" if profile["lang"] == "ar" else "Merging parts losslessly and verifying Quranic verses"
        callback(0.88, stage, message)
    raw_merged = _merge_local_parts(
        part_docs,
        project_id=project_id,
        project_title=project_title,
        profile=profile,
        compute_title=False,
    )
    final_doc = _postprocess_structured_notes(raw_merged)
    final_headings = [
        str(s.get("title") or "").strip()
        for s in (final_doc.get("sections") or [])
        if isinstance(s, dict) and s.get("title")
    ]
    final_doc["title"] = _synthesize_title_from_headings(
        final_headings,
        project_id=project_id,
        project_title=project_title,
        profile=profile,
        pipeline=pipeline,
    )
    if _count_content_blocks(final_doc) == 0:
        raise RuntimeError(
            "No structured note sections could be generated from this transcript. Check Terminal logs for model output."
        )
    print(
        f"[Tadween Notes] Completed lossless {pipeline} multi-part merge: {len(final_doc.get('sections') or [])} sections, {_count_content_blocks(final_doc)} blocks",
        flush=True,
    )
    return final_doc


def _contains_arabic(value: str) -> bool:
    return bool(re.search(r"[\u0600-\u06ff]", str(value or "")))


def _attrs_for_text(value: str, *, default_lang: str = "en", default_dir: str = "ltr") -> str:
    if _contains_arabic(value) or default_lang == "ar":
        return ' dir="rtl" lang="ar"'
    return f' dir="{html.escape(default_dir)}" lang="{html.escape(default_lang)}"'


def _render_tree_branches(
    branches: list[Any],
    *,
    default_lang: str,
    default_dir: str,
    plain_parts: list[str],
    depth: int = 0,
) -> str:
    if not branches or depth > 3:
        return ""
    items_html: list[str] = []
    for branch in branches:
        if isinstance(branch, str):
            label = branch.strip()
            note = ""
            children: list[Any] = []
        elif isinstance(branch, dict):
            label = str(branch.get("label") or branch.get("title") or branch.get("name") or "").strip()
            note = str(branch.get("note") or branch.get("description") or "").strip()
            children = branch.get("children") if isinstance(branch.get("children"), list) else []
        else:
            continue
        if not label and not note:
            continue
        attrs = _attrs_for_text(f"{label} {note}", default_lang=default_lang, default_dir=default_dir)
        node_inner = f'<div class="tree-node"{attrs}><strong>{html.escape(label)}</strong>'
        if note:
            node_inner += f'<p class="tree-note">{html.escape(note)}</p>'
            plain_parts.append(f"{'  ' * (depth + 1)}- {label}: {note}")
        else:
            plain_parts.append(f"{'  ' * (depth + 1)}- {label}")
        node_inner += "</div>"
        if children:
            node_inner += _render_tree_branches(
                children,
                default_lang=default_lang,
                default_dir=default_dir,
                plain_parts=plain_parts,
                depth=depth + 1,
            )
        items_html.append(f'<li class="tree-branch">{node_inner}</li>')
    if not items_html:
        return ""
    return f'<ul class="tree-branches">{"".join(items_html)}</ul>'


def _render_tree(tree: Any, *, default_lang: str, default_dir: str, plain_parts: list[str]) -> str:
    if not isinstance(tree, dict):
        return ""
    root_label = str(tree.get("root") or tree.get("title") or "").strip()
    branches = tree.get("branches") if isinstance(tree.get("branches"), list) else []
    if not root_label or not branches:
        return ""
    plain_parts.append(root_label)
    branches_html = _render_tree_branches(
        branches,
        default_lang=default_lang,
        default_dir=default_dir,
        plain_parts=plain_parts,
        depth=0,
    )
    if not branches_html:
        return ""
    attrs = _attrs_for_text(root_label, default_lang=default_lang, default_dir=default_dir)
    return (
        f'<div class="note-tree"{attrs}>'
        f'<div class="tree-root"><strong>{html.escape(root_label)}</strong></div>'
        f'{branches_html}'
        f'</div>'
    )


def _render_evidence_block(
    *,
    source_type: str,
    attribution: str,
    text: str,
    timestamp: str,
    default_lang: str,
    default_dir: str,
    plain_parts: list[str],
) -> str:
    clean_text = text.strip()
    if not clean_text:
        return ""
    st = str(source_type or "scholar").strip().lower()
    if st not in {"quran", "sunnah", "hadith", "ijma", "scholar", "poetry"}:
        st = "scholar"
    if st == "hadith":
        st = "sunnah"
    attr_clean = attribution.strip().rstrip(":：")
    clean_ts = _clean_timestamp(timestamp)
    attrs = _attrs_for_text(f"{attr_clean} {clean_text}", default_lang=default_lang, default_dir=default_dir)
    ts_btn = (
        f'<button class="timestamp-link" type="button" dir="ltr" data-start="{html.escape(clean_ts)}">{html.escape(clean_ts)}</button>'
        if clean_ts
        else ""
    )

    if st == "quran":
        verse_core = clean_text.strip("﴿﴾«»\"' ").rstrip(".")
        head = f'<cite class="evidence-attr">{html.escape(attr_clean)}</cite>' if attr_clean else ""
        plain_parts.append(f"{attr_clean}: ﴿{verse_core}﴾" if attr_clean else f"﴿{verse_core}﴾")
        return (
            f'<blockquote class="note-evidence is-quran" data-source-type="quran"{attrs}>'
            f'{head}'
            f'<p class="quran-verse">﴿ {html.escape(verse_core)} ﴾</p>'
            f'{ts_btn}'
            f'</blockquote>'
        )

    if st == "poetry":
        head = f'<cite class="evidence-attr">{html.escape(attr_clean)}</cite>' if attr_clean else ""
        plain_parts.append(f"{attr_clean}: {clean_text}" if attr_clean else clean_text)
        return (
            f'<blockquote class="note-evidence is-poetry" data-source-type="poetry"{attrs}>'
            f'{head}'
            f'<p class="poetry-text">{html.escape(clean_text)}</p>'
            f'{ts_btn}'
            f'</blockquote>'
        )

    head = f'<cite class="evidence-attr">{html.escape(attr_clean)}:</cite> ' if attr_clean else ""
    plain_parts.append(f"{attr_clean}: {clean_text}" if attr_clean else clean_text)
    return (
        f'<blockquote class="note-evidence is-{html.escape(st)}" data-source-type="{html.escape(st)}"{attrs}>'
        f'<p>{head}{html.escape(clean_text)}</p>'
        f'{ts_btn}'
        f'</blockquote>'
    )


def _render_block(
    block: dict[str, Any],
    *,
    doc_lang: str,
    doc_dir: str,
    root_attrs: str,
    labels: dict[str, str],
    plain_parts: list[str],
) -> str:
    btype = str(block.get("type") or "").strip().lower()

    if btype == "qa":
        items = block.get("items") if isinstance(block.get("items"), list) else []
        rows: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            q = str(item.get("question") or "").strip()
            a = str(item.get("answer") or "").strip()
            if not q and not a:
                continue
            attrs = _attrs_for_text(f"{q} {a}", default_lang=doc_lang, default_dir=doc_dir)
            q_html = f'<p class="qa-q"{attrs}><span class="qa-badge">{html.escape(labels["q_badge"])}</span> <strong>{html.escape(q)}</strong></p>' if q else ""
            a_html = f'<p class="qa-a"{attrs}><span class="qa-badge is-a">{html.escape(labels["a_badge"])}</span> <span>{html.escape(a)}</span></p>' if a else ""
            rows.append(f'<div class="qa-item">{q_html}{a_html}</div>')
            if q:
                plain_parts.append(f"{labels['q_badge']}: {q}")
            if a:
                plain_parts.append(f"{labels['a_badge']}: {a}")
        return f'<div class="note-qa"{root_attrs}>{"".join(rows)}</div>' if rows else ""

    if btype == "tree":
        return _render_tree(block, default_lang=doc_lang, default_dir=doc_dir, plain_parts=plain_parts)

    if btype == "definition":
        term = str(block.get("term") or "").strip().rstrip(":：")
        meaning = str(block.get("text") or block.get("definition") or "").strip()
        if not term and not meaning:
            return ""
        attrs = _attrs_for_text(f"{term} {meaning}", default_lang=doc_lang, default_dir=doc_dir)
        if term and meaning:
            plain_parts.append(f"{term}: {meaning}")
            return (
                f'<div class="note-definitions"{root_attrs}>'
                f'<p class="note-def"{attrs}><strong class="note-def-term">{html.escape(term)}:</strong> '
                f'<span>{html.escape(meaning)}</span></p></div>'
            )
        val = term or meaning
        plain_parts.append(val)
        return f'<div class="note-definitions"{root_attrs}><p class="note-def"{attrs}>{html.escape(val)}</p></div>'

    if btype == "numbered":
        heading = str(block.get("heading") or "").strip()
        items = [str(x).strip() for x in (block.get("items") or []) if str(x).strip()] if isinstance(block.get("items"), list) else []
        if not items:
            return ""
        out: list[str] = []
        if heading:
            out.append(f'<p class="block-subhead"{_attrs_for_text(heading, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(heading)}</p>')
            plain_parts.append(heading)
        out.append(f'<ol class="note-numbered"{root_attrs}>')
        for idx_n, val in enumerate(items, start=1):
            out.append(f'<li{_attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(val)}</li>')
            plain_parts.append(f"{idx_n}. {val}")
        out.append("</ol>")
        return "".join(out)

    if btype == "bullets":
        heading = str(block.get("heading") or "").strip()
        items = [str(x).strip() for x in (block.get("items") or []) if str(x).strip()] if isinstance(block.get("items"), list) else []
        if not items:
            return ""
        out = []
        if heading:
            out.append(f'<p class="block-subhead"{_attrs_for_text(heading, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(heading)}</p>')
            plain_parts.append(heading)
        out.append(f'<ul class="note-bullets"{root_attrs}>')
        for val in items:
            out.append(f'<li{_attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(val)}</li>')
            plain_parts.append(f"- {val}")
        out.append("</ul>")
        return "".join(out)

    if btype == "evidence":
        return _render_evidence_block(
            source_type=str(block.get("source_type") or block.get("kind") or "scholar"),
            attribution=str(block.get("attribution") or block.get("speaker") or ""),
            text=str(block.get("text") or ""),
            timestamp=str(block.get("timestamp") or ""),
            default_lang=doc_lang,
            default_dir=doc_dir,
            plain_parts=plain_parts,
        )

    if btype == "example":
        label = str(block.get("label") or labels["example"]).strip().rstrip(":：")
        val = str(block.get("text") or "").strip()
        if not val:
            return ""
        attrs = _attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)
        plain_parts.append(f"{label}: {val}")
        return f'<aside class="note-example"{attrs}><strong>{html.escape(label)}:</strong> <span>{html.escape(val)}</span></aside>'

    if btype == "chain":
        steps = [str(s).strip() for s in (block.get("steps") or []) if str(s).strip()] if isinstance(block.get("steps"), list) else []
        if not steps:
            return ""
        step_nodes: list[str] = []
        for idx_s, step in enumerate(steps):
            if idx_s > 0:
                step_nodes.append('<span class="chain-arrow" aria-hidden="true">↓</span>')
            step_nodes.append(f'<div class="chain-step"{_attrs_for_text(step, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(step)}</div>')
        plain_parts.append(" -> ".join(steps))
        return f'<div class="note-chain"{root_attrs}>{"".join(step_nodes)}</div>'

    if btype == "comparison":
        comp_title = str(block.get("title") or "").strip()
        cols = block.get("columns") if isinstance(block.get("columns"), list) else []
        valid_cols = [c for c in cols if isinstance(c, dict) and (c.get("heading") or c.get("items"))]
        if not valid_cols:
            return ""
        col_html: list[str] = []
        if comp_title:
            plain_parts.append(comp_title)
        for col in valid_cols:
            hd = str(col.get("heading") or "").strip()
            c_items = [str(x).strip() for x in (col.get("items") or []) if str(x).strip()] if isinstance(col.get("items"), list) else []
            li_html = "".join(f'<li{_attrs_for_text(x, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(x)}</li>' for x in c_items)
            col_html.append(
                f'<div class="comp-col">'
                f'<div class="comp-head"{_attrs_for_text(hd, default_lang=doc_lang, default_dir=doc_dir)}><strong>{html.escape(hd)}</strong></div>'
                f'<ul class="comp-list">{li_html}</ul>'
                f'</div>'
            )
            plain_parts.append(f"{hd}: " + " / ".join(c_items))
        title_html = f'<p class="block-subhead"{_attrs_for_text(comp_title, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(comp_title)}</p>' if comp_title else ""
        return f'<div class="note-comparison"{root_attrs}>{title_html}<div class="comp-grid">{"".join(col_html)}</div></div>'

    if btype == "annotation":
        expr = str(block.get("expression") or "").strip()
        parts_list = block.get("parts") if isinstance(block.get("parts"), list) else []
        valid_parts = [p for p in parts_list if isinstance(p, dict) and (p.get("label") or p.get("detail"))]
        if not expr and not valid_parts:
            return ""
        p_html: list[str] = []
        for p in valid_parts:
            lbl = str(p.get("label") or "").strip()
            det = str(p.get("detail") or "").strip()
            det_html = f'<span class="ann-detail">{html.escape(det)}</span>' if det else ""
            p_html.append(f'<div class="ann-part"><strong>{html.escape(lbl)}</strong>{det_html}</div>')
        plain_parts.append(f"{expr}: " + " | ".join(str(p.get("label") or "").strip() for p in valid_parts))
        return (
            f'<div class="note-annotation"{_attrs_for_text(expr, default_lang=doc_lang, default_dir=doc_dir)}>'
            f'<div class="ann-expr">{html.escape(expr)}</div>'
            f'<div class="ann-parts">{"".join(p_html)}</div>'
            f'</div>'
        )

    if btype == "paragraph":
        val = str(block.get("text") or "").strip()
        if not val:
            return ""
        plain_parts.append(val)
        return f'<p class="note-para"{_attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(val)}</p>'

    return ""



DEFAULT_DUA_AR = "«اللَّهُمَّ انْفَعْنِي بِمَا عَلَّمْتَنِي، وَعَلِّمْنِي مَا يَنْفَعُنِي، وَزِدْنِي عِلْمًا، وَارْزُقْنِي فَهْمًا وَإِخْلَاصًا.»"
DEFAULT_DUA_EN = "O Allah, benefit me with what You have taught me, teach me what will benefit me, and increase me in knowledge."


def _cover_file_path(project_id: str) -> Any:
    return settings.data_dir / "uploads" / project_id / "cover.json"


def _global_cover_template_path() -> Any:
    return settings.data_dir / "cover_template.json"


def _builtin_cover_template(is_ar: bool = True) -> dict[str, Any]:
    if not is_ar:
        return {
            "enabled": True,
            "topic": "",
            "book_lesson": "",
            "teacher": "",
            "compiled_by": "",
            "dua": DEFAULT_DUA_EN,
        }
    return {
        "enabled": True,
        "topic": str(settings.default_cover_topic or "").strip(),
        "book_lesson": str(settings.default_cover_book or "").strip(),
        "teacher": str(settings.default_cover_teacher or "").strip(),
        "compiled_by": str(settings.default_cover_compiled_by or "").strip(),
        "dua": str(settings.default_cover_dua or DEFAULT_DUA_AR).strip(),
    }


def load_default_cover_template(
    *,
    output_language: str = "ar",
    source_language: str = "ar",
) -> dict[str, Any]:
    profile = output_profile(output_language, source_language)
    is_ar = profile["lang"] != "en"
    base = _builtin_cover_template(is_ar=is_ar)
    if not is_ar:
        return base
    p = _global_cover_template_path()
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                out = dict(base)
                if "enabled" in raw:
                    out["enabled"] = bool(raw.get("enabled"))
                for key in ("topic", "book_lesson", "teacher", "compiled_by"):
                    if key in raw and raw.get(key) is not None:
                        out[key] = str(raw.get(key) or "").strip()
                if "dua" in raw and raw.get("dua") is not None:
                    out["dua"] = str(raw.get("dua") or "").strip()
                return out
        except Exception:
            pass
    return base


def save_default_cover_template(payload: dict[str, Any]) -> dict[str, Any]:
    base = load_default_cover_template(output_language="ar", source_language="ar")
    out = dict(base)
    if isinstance(payload, dict):
        if "enabled" in payload:
            out["enabled"] = bool(payload.get("enabled"))
        for key in ("topic", "book_lesson", "teacher", "compiled_by"):
            if key in payload and payload.get(key) is not None:
                out[key] = str(payload.get(key) or "").strip()
        if "dua" in payload and payload.get("dua") is not None:
            out["dua"] = str(payload.get("dua") or "").strip()
    p = _global_cover_template_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def default_cover_meta(
    *,
    topic: str = "",
    output_language: str = "ar",
    source_language: str = "ar",
) -> dict[str, Any]:
    tpl = load_default_cover_template(
        output_language=output_language,
        source_language=source_language,
    )
    out = dict(tpl)
    clean_topic = str(topic or "").strip()
    # Keep the template's Arabic topic if the project title is just an ASCII filename/placeholder
    if clean_topic:
        has_ar_topic = bool(re.search(r"[\u0600-\u06ff]", clean_topic))
        if has_ar_topic or not out.get("topic"):
            out["topic"] = clean_topic
    return out


def normalize_cover_meta(
    raw: dict[str, Any] | None,
    *,
    fallback_topic: str = "",
    output_language: str = "ar",
    source_language: str = "ar",
) -> dict[str, Any]:
    base = default_cover_meta(
        topic=fallback_topic,
        output_language=output_language,
        source_language=source_language,
    )
    if not isinstance(raw, dict):
        return base
    out = dict(base)
    if "enabled" in raw:
        out["enabled"] = bool(raw.get("enabled"))
    for key in ("topic", "book_lesson", "teacher", "compiled_by"):
        if key in raw and raw.get(key) is not None:
            out[key] = str(raw.get(key) or "").strip()
    if "dua" in raw and raw.get("dua") is not None:
        out["dua"] = str(raw.get("dua") or "").strip()
    if not out["topic"] and fallback_topic:
        out["topic"] = str(fallback_topic).strip()
    return out


def load_cover_meta(
    project_id: str,
    *,
    fallback_topic: str = "",
    output_language: str = "ar",
    source_language: str = "ar",
) -> dict[str, Any]:
    p = _cover_file_path(project_id)
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return normalize_cover_meta(
                    raw,
                    fallback_topic=fallback_topic,
                    output_language=output_language,
                    source_language=source_language,
                )
        except Exception:
            pass
    return default_cover_meta(
        topic=fallback_topic,
        output_language=output_language,
        source_language=source_language,
    )


def save_cover_meta(
    project_id: str,
    payload: dict[str, Any],
    *,
    output_language: str = "ar",
    source_language: str = "ar",
) -> dict[str, Any]:
    normalized = normalize_cover_meta(
        payload,
        fallback_topic="",
        output_language=output_language,
        source_language=source_language,
    )
    p = _cover_file_path(project_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
    return normalized


def delete_cover_meta(project_id: str) -> None:
    try:
        _cover_file_path(project_id).unlink(missing_ok=True)
    except OSError:
        pass


def render_cover_html(
    cover: dict[str, Any],
    *,
    doc_lang: str,
    doc_dir: str,
    fallback_topic: str = "",
) -> str:
    if not isinstance(cover, dict) or not cover.get("enabled", True):
        return ""
    is_ar = doc_lang != "en"
    root_attrs = f' dir="{html.escape(doc_dir)}" lang="{html.escape(doc_lang)}"'

    topic = str(cover.get("topic") or fallback_topic or "").strip()
    book_lesson = str(cover.get("book_lesson") or "").strip()
    teacher = str(cover.get("teacher") or "").strip()
    compiled_by = str(cover.get("compiled_by") or "").strip()
    dua = str(cover.get("dua") or (DEFAULT_DUA_AR if is_ar else DEFAULT_DUA_EN)).strip()

    lbl = (
        {
            "basmalah": "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
            "kicker": "تقييد وتدوين علمي",
            "topic": "الموضوع",
            "book_lesson": "الكتاب / الدرس",
            "teacher": "الشيخ / المعلم",
            "compiled_by": "تقييد وجمع",
            "dua": "دعاء طلب العلم",
            "ph_topic": "اكتب عنوان الموضوع…",
            "ph_book": "اسم الكتاب أو رقم الدرس…",
            "ph_teacher": "اسم الشيخ أو المعلم…",
            "ph_compiled": "اسم الكاتب / المقيّد…",
            "ph_dua": "اكتب دعاء طلب العلم…",
        }
        if is_ar
        else {
            "basmalah": "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
            "kicker": "STUDY NOTES · INTRODUCTION",
            "topic": "Topic",
            "book_lesson": "Book / Lesson",
            "teacher": "Teacher",
            "compiled_by": "Compiled / Written by",
            "dua": "Dua for Knowledge",
            "ph_topic": "Enter topic name…",
            "ph_book": "Enter book or lesson name…",
            "ph_teacher": "Enter teacher's name…",
            "ph_compiled": "Enter compiler / author name…",
            "ph_dua": "Enter a short dua for ilm…",
        }
    )

    def _row(field: str, label: str, val: str, ph: str) -> str:
        empty_attr = ' data-empty="true"' if not val else ""
        return (
            f'<div class="cover-meta-row"{empty_attr}>'
            f'<dt class="cover-meta-label">{html.escape(label)}</dt>'
            f'<dd class="cover-meta-val" data-cover-field="{field}" data-placeholder="{html.escape(ph)}">{html.escape(val)}</dd>'
            f'</div>'
        )

    book_pill_empty = ' data-empty="true"' if not book_lesson else ""
    dua_empty = ' data-empty="true"' if not dua else ""

    return (
        f'<section class="note-cover-page" data-cover-page="true"{root_attrs}>'
        f'<div class="cover-frame">'
        f'<p class="cover-basmalah" dir="rtl" lang="ar">{lbl["basmalah"]}</p>'
        f'<div class="cover-title-block">'
        f'<p class="cover-book-pill" data-cover-field="book_lesson" data-placeholder="{html.escape(lbl["ph_book"])}"{book_pill_empty}>{html.escape(book_lesson)}</p>'
        f'<h1 class="cover-topic" data-cover-field="topic" data-placeholder="{html.escape(lbl["ph_topic"])}">{html.escape(topic)}</h1>'
        f'</div>'
        f'<dl class="cover-meta-grid">'
        f'{_row("topic", lbl["topic"], topic, lbl["ph_topic"])}'
        f'{_row("book_lesson", lbl["book_lesson"], book_lesson, lbl["ph_book"])}'
        f'{_row("teacher", lbl["teacher"], teacher, lbl["ph_teacher"])}'
        f'{_row("compiled_by", lbl["compiled_by"], compiled_by, lbl["ph_compiled"])}'
        f'</dl>'
        f'<div class="cover-dua-box"{dua_empty}>'
        f'<p class="cover-dua-text" data-cover-field="dua" data-placeholder="{html.escape(lbl["ph_dua"])}">{html.escape(dua)}</p>'
        f'</div>'
        f'</div>'
        f'</section>'
    )


def structured_to_document(
    data: dict[str, Any],
    output_language: str = "ar",
    source_language: str = "ar",
    cover: dict[str, Any] | None = None,
    include_cover: bool = True,
) -> tuple[str, str, str, list[dict[str, Any]]]:
    profile = output_profile(output_language, source_language)
    doc_lang = str(data.get("document_language") or profile["lang"]).strip() or profile["lang"]
    doc_dir = str(data.get("document_direction") or ("rtl" if doc_lang in {"ar", "ur"} else profile["dir"])).strip()
    labels = profile["labels"]
    lesson_label = str(data.get("lesson_label") or "").strip()
    title = str(data.get("title") or labels["untitled"]).strip()
    subtitle = str(data.get("subtitle") or "").strip()
    abstract = str(data.get("abstract") or "").strip()
    sections = data.get("sections") if isinstance(data.get("sections"), list) else []
    root_attrs = f' dir="{html.escape(doc_dir)}" lang="{html.escape(doc_lang)}"'

    parts = [f'<div class="note-document"{root_attrs}>']
    if include_cover:
        eff_cover = normalize_cover_meta(
            cover,
            fallback_topic=title,
            output_language=output_language,
            source_language=source_language,
        )
        cover_html = render_cover_html(eff_cover, doc_lang=doc_lang, doc_dir=doc_dir, fallback_topic=title)
        if cover_html:
            parts.append(cover_html)
    parts.append(f'<header class="note-hero"{root_attrs}>')
    if lesson_label:
        parts.append(f'<div class="lesson-pill">{html.escape(lesson_label)}</div>')
    parts.append(f'<h1 class="note-title-double">{html.escape(title)}</h1>')
    if subtitle:
        parts.append(f'<p class="note-subtitle">{html.escape(subtitle)}</p>')
    if abstract:
        parts.append(f'<div class="note-abstract"><strong>{html.escape(labels["overview"])}</strong><p>{html.escape(abstract)}</p></div>')
    parts.append("</header>")

    outline: list[dict[str, Any]] = []
    plain_parts = [p for p in (lesson_label, title, subtitle, abstract) if p]

    overview_tree = data.get("overview_tree")
    if isinstance(overview_tree, dict):
        ot_html = _render_tree(overview_tree, default_lang=doc_lang, default_dir=doc_dir, plain_parts=plain_parts)
        if ot_html:
            parts.append(ot_html)

    section_counter = 0
    for index, section in enumerate(sections, start=1):
        if not isinstance(section, dict):
            continue
        sec_kind = str(section.get("kind") or "topic").strip().lower()
        section_title = str(section.get("title") or f"{labels['section']} {index}").strip()
        raw_start = str(section.get("source_start") or "").strip()
        raw_end = str(section.get("source_end") or "").strip()
        clean_start = _clean_timestamp(raw_start)
        clean_end = _clean_timestamp(raw_end)
        section_id = f"section-{index}"
        outline.append({"id": section_id, "title": section_title, "start": raw_start, "end": raw_end})

        if sec_kind == "revision":
            badge_text = labels["q_badge"]
        else:
            section_counter += 1
            badge_text = f"{section_counter:02d}"

        parts.append(
            f'<section id="{section_id}" class="note-section is-kind-{html.escape(sec_kind)}" '
            f'data-kind="{html.escape(sec_kind)}"{root_attrs} '
            f'data-start="{html.escape(clean_start)}" data-end="{html.escape(clean_end)}">'
        )
        parts.append(f'<div class="note-section-heading"><span class="sec-num">{html.escape(badge_text)}</span><div class="sec-title-col"><h2>{html.escape(section_title)}</h2>')
        if clean_start or clean_end:
            label = f"{clean_start}–{clean_end}" if (clean_start and clean_end and clean_start != clean_end) else (clean_start or clean_end)
            parts.append(f'<button class="timestamp-link" type="button" dir="ltr" data-start="{html.escape(clean_start or clean_end)}">{html.escape(label)}</button>')
        parts.append("</div></div>")
        plain_parts.append(section_title)

        blocks = section.get("blocks")
        if isinstance(blocks, list) and blocks:
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                rendered = _render_block(
                    block,
                    doc_lang=doc_lang,
                    doc_dir=doc_dir,
                    root_attrs=root_attrs,
                    labels=labels,
                    plain_parts=plain_parts,
                )
                if rendered:
                    parts.append(rendered)
        else:
            definitions = section.get("definitions", []) if isinstance(section.get("definitions"), list) else []
            def_rows: list[str] = []
            for definition in definitions:
                if not isinstance(definition, dict):
                    continue
                term = str(definition.get("term") or "").strip().rstrip(":：")
                meaning = str(definition.get("definition") or "").strip()
                if term and meaning:
                    attrs = _attrs_for_text(f"{term} {meaning}", default_lang=doc_lang, default_dir=doc_dir)
                    def_rows.append(
                        f'<p class="note-def"{attrs}><strong class="note-def-term">{html.escape(term)}:</strong> '
                        f'<span>{html.escape(meaning)}</span></p>'
                    )
                    plain_parts.append(f"{term}: {meaning}")
            if def_rows:
                parts.append(f'<div class="note-definitions"{root_attrs}>{"".join(def_rows)}</div>')

            for tree in (section.get("trees") or []):
                t_html = _render_tree(tree, default_lang=doc_lang, default_dir=doc_dir, plain_parts=plain_parts)
                if t_html:
                    parts.append(t_html)

            numbered = [str(x).strip() for x in (section.get("numbered_items") or []) if str(x).strip()] if isinstance(section.get("numbered_items"), list) else []
            if numbered:
                parts.append(f'<ol class="note-numbered"{root_attrs}>')
                for idx_n, val in enumerate(numbered, start=1):
                    parts.append(f'<li{_attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(val)}</li>')
                    plain_parts.append(f"{idx_n}. {val}")
                parts.append("</ol>")

            for paragraph in (section.get("paragraphs") or []):
                val = str(paragraph).strip()
                if val:
                    parts.append(f'<p class="note-para"{_attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(val)}</p>')
                    plain_parts.append(val)

            bullets = [str(x).strip() for x in (section.get("bullets") or []) if str(x).strip()] if isinstance(section.get("bullets"), list) else []
            if bullets:
                parts.append(f'<ul class="note-bullets"{root_attrs}>')
                for val in bullets:
                    parts.append(f'<li{_attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(val)}</li>')
                    plain_parts.append(f"- {val}")
                parts.append("</ul>")

            for example in (section.get("examples") or []):
                val = str(example).strip()
                if val:
                    attrs = _attrs_for_text(val, default_lang=doc_lang, default_dir=doc_dir)
                    parts.append(f'<aside class="note-example"{attrs}><strong>{html.escape(labels["example"])}:</strong> <span>{html.escape(val)}</span></aside>')
                    plain_parts.append(f"{labels['example']}: {val}")

            for quote in (section.get("quotes") or []):
                if not isinstance(quote, dict):
                    continue
                q_html = _render_evidence_block(
                    source_type=str(quote.get("kind") or "scholar"),
                    attribution=str(quote.get("speaker") or ""),
                    text=str(quote.get("text") or ""),
                    timestamp=str(quote.get("timestamp") or ""),
                    default_lang=doc_lang,
                    default_dir=doc_dir,
                    plain_parts=plain_parts,
                )
                if q_html:
                    parts.append(q_html)

            callout = str(section.get("callout") or "").strip()
            if callout:
                attrs = _attrs_for_text(callout, default_lang=doc_lang, default_dir=doc_dir)
                parts.append(f'<aside class="note-callout"{attrs}><span>{html.escape(labels["key_idea"])}</span><p>{html.escape(callout)}</p></aside>')
                plain_parts.append(callout)

        parts.append("</section>")

    questions = data.get("revision_questions") if isinstance(data.get("revision_questions"), list) else []
    questions_clean = [str(q).strip() for q in questions if str(q).strip()]
    if questions_clean:
        badge = "م" if doc_lang == "ar" else "Q"
        parts.append(f'<section class="note-section revision-block"{root_attrs}><div class="note-section-heading"><span class="sec-num">{badge}</span><div class="sec-title-col"><h2>{html.escape(labels["revision"])}</h2></div></div><ol class="note-numbered"{root_attrs}>')
        for value in questions_clean:
            parts.append(f"<li{_attrs_for_text(value, default_lang=doc_lang, default_dir=doc_dir)}>{html.escape(value)}</li>")
            plain_parts.append(value)
        parts.append("</ol></section>")

    closing = str(data.get("closing_summary") or "").strip()
    if closing:
        attrs = _attrs_for_text(closing, default_lang=doc_lang, default_dir=doc_dir)
        parts.append(f'<footer class="note-closing"{attrs}><strong>{html.escape(labels["closing"])}</strong><p>{html.escape(closing)}</p></footer>')
        plain_parts.append(closing)

    parts.append("</div>")
    final_html = sanitize_html("".join(parts))
    plain = "\n\n".join(part for part in plain_parts if part)
    return title, final_html, plain, outline


def rewrite_selection(
    text: str,
    instruction: str,
    *,
    project_id: str,
    pipeline: str,
    source_language: str = "ar",
    output_language: str = "ar",
) -> str:
    profile = output_profile(output_language, source_language)
    prompt = f"""
You are editing a selected passage inside Tadween Notes Studio.
Source language profile: {source_language_description(source_language)}.
Project output profile: {profile['name']}.
Project language instruction: {profile['instruction']}
User instruction: {instruction}

Return only the revised passage as clean HTML. Use only these tags when useful: p, strong, em, ul, ol, li, blockquote, cite, h3, table, thead, tbody, tr, th, td, div, span.
Preserve the original language and factual meaning unless the instruction explicitly asks for translation. Preserve Quranic verses accurately and scholarly terms faithfully. Do not add unsupported claims.
For Arabic or Urdu output, add dir="rtl" and the correct lang attribute to block elements.

SELECTED PASSAGE:
{text}
""".strip()
    raw = _generate(pipeline, prompt, project_id, "selection_rewrite", edit=True)
    raw = re.sub(r"```(?:html)?", "", raw, flags=re.I).replace("```", "").strip()
    return sanitize_html(raw)
