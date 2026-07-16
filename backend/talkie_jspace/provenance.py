"""Immutable fitting provenance required for every release artifact."""

from typing import Final

CORPUS_REPO: Final[str] = "Salesforce/wikitext"
CORPUS_REVISION: Final[str] = "b08601e04326c79dfdd32d625aee71d232d685c3"
CORPUS_CONFIG: Final[str] = "wikitext-103-raw-v1"
CORPUS_SPLIT: Final[str] = "train"
CORPUS_COUNT: Final[int] = 100
CORPUS_MIN_CHARS: Final[int] = 600
CORPUS_SELECTION: Final[str] = (
    f"first {CORPUS_COUNT} records with at least {CORPUS_MIN_CHARS} chars"
)
CORPUS_LICENSE_NOTE: Final[str] = (
    "Upstream card metadata declares CC-BY-SA-3.0 and GFDL; "
    "licensing prose states CC-BY-SA-4.0"
)
CORPUS_PROMPT_SHA256: Final[str] = (
    "064995b8eafba5e7b0d0cfd93a4b62618f1616f3969839a9edbcdb785cdaf617"
)

FIT_MAX_SEQ_LEN: Final[int] = 128
# The 39-source-layer graph narrowly exceeds 96 GB at 64 rows. A live
# RTX PRO 6000 preflight peaked at 90,939,656,704 allocated bytes with 56,
# leaving practical headroom on the 96 GB profile.
FIT_DIM_BATCH: Final[int] = 56
JLENS_REVISION: Final[str] = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
