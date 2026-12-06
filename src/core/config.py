"""Configuration loader with automatic Local vs. Google Colab environment detection.

Reads `configs/task_config.yaml`, resolves `${...}` placeholders, and computes
concrete 2-tier paths (persistent `data_root` on Google Drive or local project root,
and fast ephemeral `local_tmp` for video/audio).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_VAR_PATTERN = re.compile(r"\$\{([a-zA-Z0-9_.]+)\}")


def is_colab() -> bool:
    """Return True when running inside Google Colab."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return True
    try:
        import google.colab  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def _lookup_dotted(data: dict[str, Any], dotted_key: str) -> Any:
    current: Any = data
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            raise KeyError(f"Unresolved config variable '${{{dotted_key}}}'")
        current = current[part]
    return current


def _resolve_placeholders(obj: Any, root: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        return _VAR_PATTERN.sub(lambda m: str(_lookup_dotted(root, m.group(1))), obj)
    if isinstance(obj, list):
        return [_resolve_placeholders(item, root) for item in obj]
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v, root) for k, v in obj.items()}
    return obj


@dataclass(frozen=True)
class ResolvedPaths:
    code_root: Path
    data_root: Path
    local_tmp: Path
    resources_dir: Path
    raw_dir: Path
    processed_dir: Path
    splits_dir: Path
    cache_dir: Path
    outputs_dir: Path
    figures_dir: Path
    reports_dir: Path
    checkpoints_dir: Path


@dataclass
class ProjectConfig:
    raw: dict[str, Any]
    paths: ResolvedPaths
    in_colab: bool

    @property
    def mode(self) -> str:
        return str(self.raw["project"]["mode"])

    @property
    def dataset_version(self) -> str:
        return str(self.raw["project"]["dataset_version"])

    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    @property
    def timezone(self) -> str:
        return str(self.raw["project"].get("timezone", "Asia/Ho_Chi_Minh"))

    @property
    def collection_limits(self) -> dict[str, Any]:
        return dict(self.raw["collection"]["limits"][self.mode])

    def ensure_directories(self) -> None:
        """Create all runtime directories safely."""
        for p in (
            self.paths.local_tmp,
            self.paths.raw_dir,
            self.paths.processed_dir,
            self.paths.splits_dir,
            self.paths.cache_dir,
            self.paths.outputs_dir,
            self.paths.figures_dir,
            self.paths.reports_dir,
            self.paths.checkpoints_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


def load_config(
    config_path: str | Path = "configs/task_config.yaml",
    *,
    code_root: str | Path | None = None,
    data_root_override: str | Path | None = None,
    force_colab: bool | None = None,
) -> ProjectConfig:
    """Load and resolve `task_config.yaml` for either Local or Google Colab."""
    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    resolved = _resolve_placeholders(raw, raw)

    in_colab = is_colab() if force_colab is None else force_colab
    resolved_code_root = (
        Path(code_root).resolve() if code_root else cfg_path.parent.parent.resolve()
    )

    paths_cfg = resolved["paths"]
    if data_root_override is not None:
        data_root = Path(data_root_override).resolve()
    elif in_colab:
        data_root = Path(paths_cfg["drive_root"])
    else:
        data_root = resolved_code_root

    local_tmp = (
        Path(paths_cfg["local_tmp"])
        if in_colab
        else resolved_code_root / ".tmp_work"
    )

    outputs_dir = data_root / paths_cfg["outputs_dir"]
    # Dictionaries live in code_root/data/resources so GitHub-cloned code always has them
    resources_dir = resolved_code_root / paths_cfg["resources_dir"]

    resolved_paths = ResolvedPaths(
        code_root=resolved_code_root,
        data_root=data_root,
        local_tmp=local_tmp,
        resources_dir=resources_dir,
        raw_dir=data_root / paths_cfg["raw_dir"],
        processed_dir=data_root / paths_cfg["processed_dir"],
        splits_dir=data_root / paths_cfg["splits_dir"],
        cache_dir=data_root / paths_cfg["cache_dir"],
        outputs_dir=outputs_dir,
        figures_dir=outputs_dir / "figures",
        reports_dir=outputs_dir / "reports",
        checkpoints_dir=data_root / paths_cfg["checkpoints_dir"],
    )

    return ProjectConfig(raw=resolved, paths=resolved_paths, in_colab=in_colab)
