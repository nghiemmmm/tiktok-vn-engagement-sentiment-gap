r"""Vietnamese social media text preprocessor (10-step fixed pipeline).

Adapted and bug-fixed from `nmhongtram/tiktok-sentiment-analysis/code/TikTok_sentiment.ipynb`:
- Fixed regex order: strips URLs, anonymizes `@mentions` -> `@USER`, and demojizes emojis
  BEFORE punctuation filtering (using Python 3 Unicode `\w` so Vietnamese diacritics like
  `đ, ă, â, ê, ô, ơ, ư` and `@user` are preserved intact).
- Separates output columns cleanly:
  1. `raw_text`: original comment with only `@username` -> `@USER` (for LLM / human review).
  2. `cleaned_text_visobert`: cleaned + teencode normalized WITHOUT `_` word segmentation
     (optimal for `uitnlp/visobert` SentencePiece).
  3. `cleaned_text_phobert`: word-segmented with `pyvi.ViTokenizer` (`_`) + stopwords kept
     (required for `vinai/phobert-base-v2`).
  4. `cleaned_text_nostop`: segmented + stopwords removed (for EDA / WordCloud only).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

try:
    import emoji  # type: ignore
except ImportError:
    emoji = None

try:
    from pyvi import ViTokenizer  # type: ignore
except ImportError:
    ViTokenizer = None

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@[\w.\-]+")
_ELONGATION_RE = re.compile(r"(.)\1{2,}")
_SPECIAL_CHARS_RE = re.compile(r"[^\w\s!?@]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_EMOJI_TOKEN_RE = re.compile(r":[a-z0-9_]+:")


def load_teencode_dict(path: str | Path) -> tuple[dict[str, str], dict[str, str]]:
    """Load `teencode4.txt` into (space_form_dict, underscore_form_dict)."""
    space_map: dict[str, str] = {}
    underscore_map: dict[str, str] = {}
    file_path = Path(path)
    if not file_path.exists():
        return space_map, underscore_map
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if "\t" not in line:
                continue
            key, val = line.strip().split("\t", 1)
            k_clean, v_clean = key.strip().lower(), val.strip().lower()
            if k_clean:
                space_map[k_clean] = v_clean
                underscore_map[k_clean.replace(" ", "_")] = v_clean.replace(" ", "_")
    return space_map, underscore_map


def load_stopwords(path: str | Path) -> set[str]:
    """Load `vietnamese-stopwords.txt` into underscore-joined set for segmented tokens."""
    file_path = Path(path)
    if not file_path.exists():
        return set()
    words: set[str] = set()
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            w = line.strip().lower().replace(" ", "_")
            if w:
                words.add(w)
    return words


def _demojize(text: str) -> str:
    if emoji is None:
        return text
    return emoji.demojize(text, delimiters=(" :", ": "))


def _replace_merge_phrases(text: str, merge_phrases: list[str]) -> str:
    for phrase in merge_phrases:
        p = phrase.strip().lower()
        if not p:
            continue
        underscored = p.replace(" ", "_")
        text = re.sub(rf"\b{re.escape(p)}\b", underscored, text, flags=re.IGNORECASE)
    return text


class VietnameseTextCleaner:
    """Reusable 10-step Vietnamese TikTok comment cleaner."""

    def __init__(
        self,
        *,
        teencode_path: str | Path | None = None,
        stopwords_path: str | Path | None = None,
        merge_phrases: list[str] | None = None,
        mention_token: str = "@USER",
    ) -> None:
        self.space_teencode, self.underscore_teencode = (
            load_teencode_dict(teencode_path) if teencode_path else ({}, {})
        )
        self.stopwords = load_stopwords(stopwords_path) if stopwords_path else set()
        self.merge_phrases = list(merge_phrases or [])
        self.mention_token = mention_token

    def anonymize_raw(self, text: str) -> str:
        """Keep original text natural for LLM, only normalizing NFC and anonymizing @mentions."""
        norm = unicodedata.normalize("NFC", str(text or ""))
        norm = _MENTION_RE.sub(self.mention_token, norm)
        return _MULTI_SPACE_RE.sub(" ", norm).strip()

    def _base_normalize(self, text: str) -> str:
        s = unicodedata.normalize("NFC", str(text or ""))
        s = _URL_RE.sub(" ", s)
        s = _MENTION_RE.sub(f" {self.mention_token} ", s)
        s = s.lower()
        s = _demojize(s)
        s = _ELONGATION_RE.sub(r"\1", s)
        # Preserve emoji tokens (:smiling_face:) by turning colons into spaces cleanly
        s = s.replace(":", " ")
        s = _SPECIAL_CHARS_RE.sub(" ", s)
        s = _MULTI_SPACE_RE.sub(" ", s).strip()
        return s

    def clean_all_views(self, text: str) -> dict[str, str]:
        """Return all 4 standardized text views for a single comment."""
        raw_text = self.anonymize_raw(text)
        base = self._base_normalize(text)

        # View 1: ViSoBERT (SentencePiece — NO `_` word segmentation, teencode normalized)
        visobert_tokens = [self.space_teencode.get(tok, tok) for tok in base.split()]
        cleaned_visobert = _MULTI_SPACE_RE.sub(" ", " ".join(visobert_tokens)).strip()

        # View 2: PhoBERT (ViTokenizer word segmentation with `_`, stopwords kept)
        merged = _replace_merge_phrases(cleaned_visobert, self.merge_phrases)
        if ViTokenizer is not None and merged:
            segmented_str = ViTokenizer.tokenize(merged)
        else:
            segmented_str = merged
        phobert_tokens = [self.underscore_teencode.get(tok, tok) for tok in segmented_str.split()]
        cleaned_phobert = " ".join(phobert_tokens).strip()

        # View 3: EDA / WordCloud (segmented + stopwords removed + drop @user tag)
        mention_lower = self.mention_token.lower()
        nostop_tokens = [
            tok for tok in phobert_tokens
            if tok not in self.stopwords and tok != mention_lower
        ]
        cleaned_nostop = " ".join(nostop_tokens).strip()

        return {
            "raw_text": raw_text,
            "cleaned_text_visobert": cleaned_visobert,
            "cleaned_text_phobert": cleaned_phobert,
            "cleaned_text_nostop": cleaned_nostop,
        }
