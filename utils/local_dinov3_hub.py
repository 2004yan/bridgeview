"""Use a local DINOv3 repo (or zip) for RoMaV2 instead of torch.hub GitHub download."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

DINOV3_COMMIT = "adc254450203739c8149213a7a69d8d905b4fcfa"
ENV_DINOV3_REPO = "ROMAV2_DINOV3_REPO"


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_hubconf_root(path: Path) -> Path | None:
    path = path.expanduser().resolve()
    if (path / "hubconf.py").is_file():
        return path
    if path.is_dir():
        for child in sorted(path.iterdir()):
            if child.is_dir() and (child / "hubconf.py").is_file():
                return child
    return None


def _extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".dinov3_extracted"
    if marker.is_file():
        existing = _find_hubconf_root(extract_dir)
        if existing is not None:
            return existing

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    root = _find_hubconf_root(extract_dir)
    if root is None:
        raise FileNotFoundError(
            f"Extracted {zip_path} into {extract_dir}, but no hubconf.py was found."
        )
    marker.write_text(str(zip_path.resolve()), encoding="utf-8")
    return root


def _default_zip_candidates() -> list[Path]:
    root = _package_root()
    return [
        root / "facebookresearch-dinov3-adc2544.zip",
        Path("${WORK_ROOT}/Bridgeview/facebookresearch-dinov3-adc2544.zip"),
        root / f"{DINOV3_COMMIT}.zip",
    ]


def resolve_dinov3_hub_root(
    *,
    local_repo: str = "",
    local_zip: str = "",
    extract_dir: str = "",
) -> Path | None:
    """Resolve directory containing hubconf.py. Does not download from GitHub."""
    if local_repo:
        root = _find_hubconf_root(Path(local_repo))
        if root is None:
            raise FileNotFoundError(f"--dinov3_local_repo has no hubconf.py: {local_repo}")
        return root

    zip_path: Path | None = None
    zip_candidates: list[Path] = []
    if local_zip:
        zip_candidates.append(Path(local_zip).expanduser())
    zip_candidates.extend(_default_zip_candidates())
    for candidate in zip_candidates:
        if candidate.is_file():
            zip_path = candidate
            break

    if zip_path is not None:
        out = Path(extract_dir).expanduser() if extract_dir else _package_root() / "dinov3_adc2544_hub"
        return _extract_zip(zip_path, out)

    for candidate in (
        _package_root() / "dinov3_adc2544_hub",
        _package_root() / f"facebookresearch-dinov3-{DINOV3_COMMIT}",
        Path(f"${WORK_ROOT}/Bridgeview/dinov3_adc2544_hub"),
    ):
        root = _find_hubconf_root(candidate)
        if root is not None:
            return root

    return None


def configure_dinov3_local_hub(
    *,
    local_repo: str = "",
    local_zip: str = "",
    extract_dir: str = "",
    verbose: bool = True,
) -> str | None:
    """Set ROMAV2_DINOV3_REPO for romav2.features.Descriptor. Returns repo path or None."""
    if os.environ.get(ENV_DINOV3_REPO, "").strip():
        repo = Path(os.environ[ENV_DINOV3_REPO]).expanduser()
        if (repo / "hubconf.py").is_file() or _find_hubconf_root(repo) is not None:
            if verbose:
                print(f"[dinov3] Using ROMAV2_DINOV3_REPO={os.environ[ENV_DINOV3_REPO]}")
            return os.environ[ENV_DINOV3_REPO]

    root = resolve_dinov3_hub_root(
        local_repo=local_repo,
        local_zip=local_zip,
        extract_dir=extract_dir,
    )
    if root is None:
        if ENV_DINOV3_REPO in os.environ:
            del os.environ[ENV_DINOV3_REPO]
        return None

    repo_str = str(root.resolve())
    os.environ[ENV_DINOV3_REPO] = repo_str
    if verbose:
        print(f"[dinov3] Local hub (no GitHub zip download): {repo_str}")
    return repo_str
