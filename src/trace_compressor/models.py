"""Utilities and CLI for offline / air-gapped model storage and resolution."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
from typing import Any, Literal

import yaml

ENV_MODELS_DIR = "TRACE_COMPRESSOR_MODELS_DIR"
ENV_OFFLINE = "TRACE_COMPRESSOR_OFFLINE"
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})


def safe_model_dirname(model_name: str) -> str:
    """Convert a HuggingFace repo ID (e.g. ``org/repo``) to a portable directory name."""
    cleaned = model_name.strip().strip("/\\")
    return cleaned.replace("\\", "--").replace("/", "--")


def is_offline_mode(local_files_only: bool | None = None) -> bool:
    """Return True when offline/local-only loading is forced by arg or environment."""
    if local_files_only is not None:
        return bool(local_files_only)
    for var in (ENV_OFFLINE, "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        val = os.environ.get(var, "").strip().lower()
        if val in _TRUTHY_VALUES:
            return True
    return False


def _looks_like_filesystem_path(name: str) -> bool:
    stripped = name.strip()
    return stripped.startswith(("/", "./", "../", "~")) or os.path.sep in stripped and (
        stripped.startswith(".") or Path(stripped).drive != ""
    )


def resolve_model_source(
    model_name: str,
    *,
    models_dir: str | Path | None = None,
    local_files_only: bool | None = None,
) -> tuple[str, bool]:
    """Resolve ``model_name`` against local paths or ``models_dir`` for offline use.

    Returns ``(resolved_model_name_or_path, effective_local_files_only)``.
    """
    offline = is_offline_mode(local_files_only)
    direct = Path(model_name).expanduser()
    if direct.exists() and direct.is_dir():
        return str(direct.resolve()), True

    base_raw = models_dir if models_dir is not None else os.environ.get(ENV_MODELS_DIR)
    if base_raw is not None and str(base_raw).strip():
        base = Path(base_raw).expanduser()
        leaf = model_name.strip().replace("\\", "/").rsplit("/", 1)[-1]
        candidates = (
            base / safe_model_dirname(model_name),
            base / model_name,
            base / leaf,
        )
        for cand in candidates:
            if cand.exists() and cand.is_dir():
                return str(cand.resolve()), True

    if offline and _looks_like_filesystem_path(model_name):
        raise FileNotFoundError(
            f"Local model directory not found: {model_name!r}. "
            f"Download weights with 'trace-compressor-models download' or verify the path."
        )

    return model_name, offline


def download_model(
    model_name: str,
    target_dir: str | Path,
    *,
    kind: Literal["embedding", "nli"] = "embedding",
) -> Path:
    """Download a model and save it as a portable self-contained local directory."""
    dest = Path(target_dir).expanduser().resolve() / safe_model_dirname(model_name)
    dest.mkdir(parents=True, exist_ok=True)

    if kind == "embedding":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        model.save(str(dest))
        return dest

    if kind == "nli":
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Downloading NLI models requires optional dependencies: "
                "pip install 'trace-compressor[nli]'"
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        tokenizer.save_pretrained(str(dest))
        model.save_pretrained(str(dest))
        return dest

    raise ValueError(f"Unsupported model kind: {kind!r}")


def collect_config_models(
    config_path: str | Path,
    presets: Sequence[str] | None = None,
) -> list[tuple[str, Literal["embedding", "nli"]]]:
    """Collect unique ``(model_name, kind)`` pairs declared in a YAML config."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must define a YAML mapping")

    sections: list[dict[str, Any]]
    if "presets" in data and isinstance(data["presets"], dict):
        all_presets = data["presets"]
        chosen_names = list(presets) if presets is not None else list(all_presets.keys())
        sections = []
        for pname in chosen_names:
            if pname not in all_presets:
                available = ", ".join(sorted(all_presets))
                raise KeyError(f"Unknown preset '{pname}'. Available: {available}")
            sec = all_presets[pname]
            if isinstance(sec, dict):
                sections.append(sec)
    else:
        sections = [data]

    found: dict[tuple[str, Literal["embedding", "nli"]], None] = {}
    for sec in sections:
        for entry in sec.get("scorers", []) or []:
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            params = entry.get("params") or {}
            if not isinstance(params, dict):
                continue
            model_name = params.get("model_name")
            if not isinstance(model_name, str) or not model_name.strip():
                continue
            scorer_name = str(entry.get("name", "")).strip().lower()
            kind: Literal["embedding", "nli"] = (
                "nli" if scorer_name == "nli_decision" else "embedding"
            )
            found[(model_name.strip(), kind)] = None

    return list(found.keys())


def download_preset_models(
    config_path: str | Path,
    target_dir: str | Path,
    *,
    presets: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Download all models required by the specified config presets into ``target_dir``."""
    specs = collect_config_models(config_path, presets=presets)
    downloaded: dict[str, Path] = {}
    for model_name, kind in specs:
        downloaded[model_name] = download_model(model_name, target_dir, kind=kind)
    return downloaded


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for listing and pre-downloading local model weights."""
    parser = argparse.ArgumentParser(
        prog="trace-compressor-models",
        description="Manage local/offline model weights for trace-compressor.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_cmd = subparsers.add_parser(
        "list", help="List models required by config presets and check local availability."
    )
    list_cmd.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    list_cmd.add_argument("--presets", nargs="*", default=None, help="Optional preset filter")
    list_cmd.add_argument(
        "--models-dir",
        default=None,
        help=f"Local models directory (defaults to ${ENV_MODELS_DIR})",
    )

    dl_cmd = subparsers.add_parser(
        "download",
        help="Download models referenced by config presets to a portable local directory.",
    )
    dl_cmd.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    dl_cmd.add_argument(
        "--output",
        required=True,
        help="Target directory where portable model folders will be saved",
    )
    dl_cmd.add_argument("--presets", nargs="*", default=None, help="Optional preset filter")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "list":
        specs = collect_config_models(args.config, presets=args.presets)
        for model_name, kind in specs:
            resolved, offline_ready = resolve_model_source(
                model_name, models_dir=args.models_dir
            )
            status = (
                f"LOCAL ({resolved})"
                if resolved != model_name
                else ("HF_CACHE/DEFAULT" if offline_ready else "REMOTE/HF")
            )
            print(f"[{kind:9s}] {model_name} -> {status}")
        return 0

    if args.command == "download":
        results = download_preset_models(args.config, args.output, presets=args.presets)
        for model_name, dest in results.items():
            print(f"Saved {model_name} -> {dest}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
