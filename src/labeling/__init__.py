"""Stage 4: LLM-assisted batch labeling, cache, agreement QA, and leak-free splitting."""

from .batching import run_batch_labeling
from .cache import LabelCache, make_cache_key
from .llm_client import BatchLabelResponse, CommentLabelItem, OpenAIStrictClient
from .qa_metrics import bootstrap_ci, cohen_kappa, generate_qa_report, krippendorff_alpha, raw_agreement
from .splitter import export_human_annotation_files, merge_human_labels_and_split

__all__ = [
    "CommentLabelItem",
    "BatchLabelResponse",
    "OpenAIStrictClient",
    "LabelCache",
    "make_cache_key",
    "run_batch_labeling",
    "raw_agreement",
    "cohen_kappa",
    "krippendorff_alpha",
    "bootstrap_ci",
    "generate_qa_report",
    "export_human_annotation_files",
    "merge_human_labels_and_split",
]
