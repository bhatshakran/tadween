from __future__ import annotations

import json
import re
import threading
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import httpx

from ..config import settings

# Canonical 114 Surah Arabic names (without "سورة" prefix)
SURAH_NAMES: dict[int, str] = {
    1: "الفاتحة", 2: "البقرة", 3: "آل عمران", 4: "النساء", 5: "المائدة", 6: "الأنعام",
    7: "الأعراف", 8: "الأنفال", 9: "التوبة", 10: "يونس", 11: "هود", 12: "يوسف",
    13: "الرعد", 14: "إبراهيم", 15: "الحجر", 16: "النحل", 17: "الإسراء", 18: "الكهف",
    19: "مريم", 20: "طه", 21: "الأنبياء", 22: "الحج", 23: "المؤمنون", 24: "النور",
    25: "الفرقان", 26: "الشعراء", 27: "النمل", 28: "القصص", 29: "العنكبوت", 30: "الروم",
    31: "لقمان", 32: "السجدة", 33: "الأحزاب", 34: "سبأ", 35: "فاطر", 36: "يس",
    37: "الصافات", 38: "ص", 39: "الزمر", 40: "غافر", 41: "فصلت", 42: "الشورى",
    43: "الزخرف", 44: "الدخان", 45: "الجاثية", 46: "الأحقاف", 47: "محمد", 48: "الفتح",
    49: "الحجرات", 50: "ق", 51: "الذاريات", 52: "الطور", 53: "النجم", 54: "القمر",
    55: "الرحمن", 56: "الواقعة", 57: "الحديد", 58: "المجادلة", 59: "الحشر", 60: "الممتحنة",
    61: "الصف", 62: "الجمعة", 63: "المنافقون", 64: "التغابن", 65: "الطلاق", 66: "التحريم",
    67: "الملك", 68: "القلم", 69: "الحاقة", 70: "المعارج", 71: "نوح", 72: "الجن",
    73: "المزمل", 74: "المدثر", 75: "القيامة", 76: "الإنسان", 77: "المرسلات", 78: "النبأ",
    79: "النازعات", 80: "عبس", 81: "التكوير", 82: "الانفطار", 83: "المطففين", 84: "الانشقاق",
    85: "البروج", 86: "الطارق", 87: "الأعلى", 88: "الغاشية", 89: "الفجر", 90: "البلد",
    91: "الشمس", 92: "الليل", 93: "الضحى", 94: "الشرح", 95: "التين", 96: "العلق",
    97: "القدر", 98: "البينة", 99: "الزلزلة", 100: "العاديات", 101: "القارعة", 102: "التكاثر",
    103: "العصر", 104: "الهمزة", 105: "الفيل", 106: "قريش", 107: "الماعون", 108: "الكوثر",
    109: "الكافرون", 110: "النصر", 111: "المسد", 112: "الإخلاص", 113: "الفلق", 114: "الناس",
}

QURAN_MIRRORS: tuple[str, ...] = (
    "https://quran-json.risanb.com/text/simple/quran.json",
    "https://cdn.jsdelivr.net/npm/quran-json@3.1.2/dist/quran.json",
    "https://api.alquran.cloud/v1/quran/quran-simple",
)

# High-frequency particles skipped during inverted-index candidate retrieval (still scored in SequenceMatcher)
_STOPWORDS = {
    "في", "من", "الي", "علي", "عن", "ان", "ما", "لا", "هو", "هم", "الله", "الذين", "الذي",
    "ولا", "وما", "انهم", "كان", "كانوا", "قال", "قالوا", "ثم", "او", "بل", "قد", "لم", "لن",
    "به", "بها", "بهم", "له", "لهم", "لها", "فيه", "فيها", "فيهم", "منه", "منهم", "منها",
    "عليهم", "عليه", "هذا", "ذلك", "تلك", "كل", "اذا", "اذ", "يا", "ايها", "رب", "انك",
}

_ARABIC_MARKS_RE = re.compile(
    r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640\ufdf0-\ufdff]"
)
_NON_ARABIC_WORD_RE = re.compile(r"[^\u0621-\u063a\u0641-\u064a\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

_LOAD_LOCK = threading.Lock()
_INDEX: dict[str, Any] | None = None


def cache_file_path() -> Path:
    return settings.data_dir / "cache" / "quran.json"


def is_cache_ready() -> bool:
    p = cache_file_path()
    return p.exists() and p.stat().st_size > 200_000


def normalize_arabic(text: str) -> str:
    """Normalize Arabic/Uthmani text into clean consonantal tokens for deterministic fuzzy matching."""
    s = str(text or "")
    # Remove Uthmani small letters, pause marks, diacritics, and tatweel
    s = _ARABIC_MARKS_RE.sub("", s)
    # Unify Alef forms (including Alef Wasla ٱ)
    s = s.replace("ٱ", "ا").replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    # Unify Teh Marbuta, Alef Maksura, and Hamza carriers
    s = s.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    # Remove punctuation & non-Arabic symbols
    s = _NON_ARABIC_WORD_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def _parse_quran_payload(raw: Any) -> list[dict[str, Any]]:
    """Parse any of the supported Quran JSON schemas into flat verse records."""
    verses: list[dict[str, Any]] = []

    # Case 1: Already normalized Tadween cache format: {"verses": [...]}
    if isinstance(raw, dict) and isinstance(raw.get("verses"), list) and raw["verses"]:
        first = raw["verses"][0]
        if isinstance(first, dict) and "surah" in first and "ayah" in first and "text" in first:
            return raw["verses"]

    # Case 2: alquran.cloud format: {"data": {"surahs": [{"number": 1, "name": "...", "ayahs": [{"numberInSurah": 1, "text": "..."}]}]}}
    if isinstance(raw, dict) and isinstance(raw.get("data"), dict) and isinstance(raw["data"].get("surahs"), list):
        for surah in raw["data"]["surahs"]:
            s_num = int(surah.get("number") or 0)
            if not s_num:
                continue
            s_name = SURAH_NAMES.get(s_num) or str(surah.get("name") or "").replace("سُورَةُ", "").replace("سورة", "").strip()
            for ay in surah.get("ayahs") or []:
                a_num = int(ay.get("numberInSurah") or ay.get("number") or 0)
                txt = str(ay.get("text") or "").strip()
                if a_num and txt:
                    verses.append({"surah": s_num, "surah_name": s_name, "ayah": a_num, "text": txt})
        return verses

    # Case 3: risan/quran-json v3 or risanb.com: list of chapters [{"id": 1, "name": "...", "verses": [{"id": 1, "text": "..."}]}]
    chapters: list[Any] = []
    if isinstance(raw, list):
        chapters = raw
    elif isinstance(raw, dict) and isinstance(raw.get("chapters"), list):
        chapters = raw["chapters"]

    for ch in chapters:
        if not isinstance(ch, dict):
            continue
        s_num = int(ch.get("id") or ch.get("number") or 0)
        if not s_num:
            continue
        s_name = SURAH_NAMES.get(s_num) or str(ch.get("name") or "").replace("سورة", "").strip()
        for v in ch.get("verses") or []:
            if not isinstance(v, dict):
                continue
            a_num = int(v.get("id") or v.get("verse") or 0)
            txt = str(v.get("text") or "").strip()
            if a_num and txt:
                verses.append({"surah": s_num, "surah_name": s_name, "ayah": a_num, "text": txt})

    return verses


def _build_index(verses: list[dict[str, Any]]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    inv: dict[str, list[int]] = defaultdict(list)

    for idx, v in enumerate(verses):
        norm = normalize_arabic(v["text"])
        words = norm.split()
        entry = {
            "surah": int(v["surah"]),
            "surah_name": str(v.get("surah_name") or SURAH_NAMES.get(int(v["surah"]), "")),
            "ayah": int(v["ayah"]),
            "text": str(v["text"]).strip(),
            "norm": norm,
            "words": words,
            "word_set": set(words),
        }
        entries.append(entry)
        seen_tokens: set[str] = set()
        for w in words:
            if len(w) >= 3 and w not in _STOPWORDS and w not in seen_tokens:
                inv[w].append(idx)
                seen_tokens.add(w)
            # Also index 4-char prefixes to survive prefix/suffix typos (e.g., و/ف/ب/ل attached)
            if len(w) >= 5 and w not in _STOPWORDS:
                stem = w[1:] if w[0] in {"و", "ف", "ب", "ل", "ك"} else w
                if len(stem) >= 3 and stem not in _STOPWORDS and stem not in seen_tokens:
                    inv[stem].append(idx)
                    seen_tokens.add(stem)

    return {"entries": entries, "inv": inv}


def ensure_quran_corpus(allow_download: bool = True) -> dict[str, Any] | None:
    """Load the offline Quran index from local cache (downloading once if missing)."""
    global _INDEX
    if _INDEX is not None:
        return _INDEX

    with _LOAD_LOCK:
        if _INDEX is not None:
            return _INDEX
        path = cache_file_path()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                verses = _parse_quran_payload(raw)
                if len(verses) >= 6000:
                    _INDEX = _build_index(verses)
                    return _INDEX
            except Exception as exc:
                print(f"[Tadween Quran] Local cache unreadable ({exc}); refreshing...", flush=True)

        if not allow_download:
            return None

        for url in QURAN_MIRRORS:
            try:
                print(f"[Tadween Quran] Downloading offline Quran corpus (one-time) from {url}...", flush=True)
                resp = httpx.get(url, timeout=25.0, follow_redirects=True)
                resp.raise_for_status()
                raw = resp.json()
                verses = _parse_quran_payload(raw)
                if len(verses) >= 6000:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(
                        json.dumps({"source": url, "verses": verses}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    _INDEX = _build_index(verses)
                    print(f"[Tadween Quran] Cached {len(verses)} verified ayahs offline at {path}", flush=True)
                    return _INDEX
            except Exception as exc:
                print(f"[Tadween Quran] Mirror {url} failed: {exc}", flush=True)

        return None


def _score_query_against_span(q_norm: str, q_words: list[str], target_norm: str, target_words: list[str]) -> tuple[float, bool]:
    """Return (score, is_partial_span) comparing normalized query against an ayah (or 2-ayah span)."""
    if not q_norm or not target_norm:
        return 0.0, False

    full_ratio = SequenceMatcher(None, q_norm, target_norm).ratio()
    if full_ratio >= 0.72:
        return full_ratio, False

    # Token-level overlap + contiguous sliding window for partial recitation of a longer ayah
    q_len = len(q_words)
    t_len = len(target_words)
    if q_len < 3 or t_len == 0:
        return full_ratio, False

    if t_len > q_len + 3:
        best_win = 0.0
        win_len = min(t_len, q_len + 2)
        for start in range(0, t_len - win_len + 1):
            sub_str = " ".join(target_words[start : start + win_len])
            r = SequenceMatcher(None, q_norm, sub_str).ratio()
            if r > best_win:
                best_win = r
        if best_win > full_ratio:
            return best_win, True

    return full_ratio, False


def _extract_matching_subspan(q_words: list[str], orig_text: str) -> str:
    """When teacher quoted a short excerpt from a very long ayah, extract the exact matching verified words."""
    orig_words = orig_text.split()
    norm_orig = [normalize_arabic(w) for w in orig_words]
    q_norm = " ".join(q_words)
    w_len = min(len(orig_words), max(len(q_words), 4))
    best_r = 0.0
    best_span = (0, len(orig_words))
    for delta in (-1, 0, 1, 2):
        cur_len = max(3, min(len(orig_words), w_len + delta))
        for start in range(0, len(orig_words) - cur_len + 1):
            cand = " ".join(norm_orig[start : start + cur_len])
            r = SequenceMatcher(None, q_norm, cand).ratio()
            if r > best_r:
                best_r = r
                best_span = (start, start + cur_len)
    s, e = best_span
    excerpt = " ".join(orig_words[s:e])
    prefix = "… " if s > 0 else ""
    suffix = " …" if e < len(orig_words) else ""
    return f"{prefix}{excerpt}{suffix}"


def match_ayah(query_text: str, *, index: dict[str, Any] | None = None, allow_download: bool = True) -> dict[str, Any] | None:
    """Fuzzy-match a spoken/transcribed Quranic quote against all 6,236 verified ayahs.

    Returns {"surah": int, "surah_name": str, "ayah_ref": str, "text": str, "score": float}
    or None if no high-confidence match exists.
    """
    idx_data = index if index is not None else ensure_quran_corpus(allow_download=allow_download)
    if not idx_data:
        return None

    clean_q = str(query_text or "").strip("﴿﴾«»\"' .،؛:")
    q_norm = normalize_arabic(clean_q)
    q_words = q_norm.split()
    if len(q_words) < 3 or len(q_norm) < 12:
        return None

    entries: list[dict[str, Any]] = idx_data["entries"]
    inv: dict[str, list[int]] = idx_data["inv"]

    # 1. Fast candidate retrieval via inverted token index
    counts: dict[int, int] = defaultdict(int)
    for w in q_words:
        if len(w) >= 3 and w not in _STOPWORDS:
            for vid in inv.get(w, ()):
                counts[vid] += 1
            if len(w) >= 5 and w[0] in {"و", "ف", "ب", "ل", "ك"}:
                stem = w[1:]
                if stem not in _STOPWORDS:
                    for vid in inv.get(stem, ()):
                        counts[vid] += 1

    # Fallback: if query consists almost entirely of short/common words (e.g. "قل هو الله أحد"), score all short ayahs
    if not counts:
        candidate_ids = [i for i, e in enumerate(entries) if abs(len(e["words"]) - len(q_words)) <= 5][:120]
    else:
        candidate_ids = [vid for vid, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:45]]

    best_match: dict[str, Any] | None = None
    best_score = 0.0

    for vid in candidate_ids:
        entry = entries[vid]
        score, is_partial = _score_query_against_span(q_norm, q_words, entry["norm"], entry["words"])
        if score > best_score:
            best_score = score
            if is_partial and len(entry["words"]) > 35 and len(q_words) < len(entry["words"]) * 0.45:
                final_text = _extract_matching_subspan(q_words, entry["text"])
            else:
                final_text = entry["text"]
            best_match = {
                "surah": entry["surah"],
                "surah_name": entry["surah_name"],
                "ayah_ref": str(entry["ayah"]),
                "text": final_text,
                "score": round(score, 4),
            }

        # Also check 2 consecutive ayahs within the same Surah when query is longer than a single ayah
        if vid + 1 < len(entries) and len(q_words) > len(entry["words"]) + 2:
            nxt = entries[vid + 1]
            if nxt["surah"] == entry["surah"]:
                combo_norm = f"{entry['norm']} {nxt['norm']}"
                combo_words = entry["words"] + nxt["words"]
                combo_score, _ = _score_query_against_span(q_norm, q_words, combo_norm, combo_words)
                if combo_score > best_score + 0.04:
                    best_score = combo_score
                    best_match = {
                        "surah": entry["surah"],
                        "surah_name": entry["surah_name"],
                        "ayah_ref": f"{entry['ayah']}–{nxt['ayah']}",
                        "text": f"{entry['text']} ۝ {nxt['text']}",
                        "score": round(combo_score, 4),
                    }

    # Strict threshold: never swap in a verse unless match confidence is genuinely high
    threshold = 0.66 if len(q_words) >= 6 else 0.76
    if best_match and best_score >= threshold:
        return best_match
    return None


def verify_structured_notes(
    data: dict[str, Any],
    *,
    index: dict[str, Any] | None = None,
    allow_download: bool = True,
) -> dict[str, Any]:
    """Deterministically verify all Quranic evidence blocks against the offline mushaf corpus."""
    if not isinstance(data, dict):
        return data
    sections = data.get("sections")
    if not isinstance(sections, list):
        return data

    # Quick check: skip loading corpus if document has zero Quran/verse candidates
    has_candidate = False
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        for blk in sec.get("blocks") or []:
            if not isinstance(blk, dict):
                continue
            if str(blk.get("type") or "").lower() == "evidence":
                st = str(blk.get("source_type") or blk.get("kind") or "").lower()
                attr = str(blk.get("attribution") or blk.get("speaker") or "")
                if st == "quran" or "قوله تعالى" in attr or "قال الله" in attr or "سورة" in attr:
                    has_candidate = True
                    break
        if has_candidate:
            break

    if not has_candidate:
        return data

    idx_data = index if index is not None else ensure_quran_corpus(allow_download=allow_download)
    if not idx_data:
        return data

    verified_count = 0
    for sec in sections:
        if not isinstance(sec, dict):
            continue
        for blk in sec.get("blocks") or []:
            if not isinstance(blk, dict):
                continue
            if str(blk.get("type") or "").lower() != "evidence":
                continue
            st = str(blk.get("source_type") or blk.get("kind") or "").lower()
            attr = str(blk.get("attribution") or blk.get("speaker") or "")
            is_quran_block = st == "quran" or "قوله تعالى" in attr or "قال الله" in attr
            if not is_quran_block:
                continue

            raw_text = str(blk.get("text") or "").strip()
            if not raw_text:
                continue

            matched = match_ayah(raw_text, index=idx_data, allow_download=False)
            if matched:
                blk["source_type"] = "quran"
                blk["text"] = matched["text"]
                blk["attribution"] = f"قوله تعالى (سورة {matched['surah_name']}: {matched['ayah_ref']})"
                verified_count += 1
                print(
                    f"[Tadween Quran] Verified -> سورة {matched['surah_name']}: {matched['ayah_ref']} (score={matched['score']:.2f})",
                    flush=True,
                )

    if verified_count:
        print(f"[Tadween Quran] Verified {verified_count} Quranic verse(s) against offline corpus.", flush=True)
    return data
