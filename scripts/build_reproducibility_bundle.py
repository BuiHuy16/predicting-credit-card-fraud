"""Build the deduplicated V6/V7 artifact handoff without changing originals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/reproducibility"
MANIFEST = ROOT / "experiments/reproducibility/reproducibility_manifest.json"
SUPPORT = (
    "datasets/raw/sample_submission.csv",
    "experiments/deep_optimization/optimal_v6/final_manifest.json",
    "experiments/deep_optimization/optimal_v7/final_manifest.json",
    "scripts/rebuild_final_submissions.py",
    "requirements.txt",
)
RESTORE = """# Khôi phục submission V6/V7

Giải nén toàn bộ ZIP vào một thư mục trống, giữ nguyên cây đường dẫn trong archive.
Từ thư mục đó, cài `requirements.txt` trong môi trường Python riêng nếu cần.
Sau đó chạy:

    python -m scripts.rebuild_final_submissions --version v6 --output-dir reproduced
    python -m scripts.rebuild_final_submissions --version v7 --output-dir reproduced

Entry point chỉ đọc artifact, kiểm tra SHA-256 và ghi CSV vào `reproduced/`.
Danh sách dung lượng/hash từng file nằm ở
`experiments/reproducibility/fin04_bundle_manifest.json` inside the historical
ZIP layout; the repository copy is `experiments/reproducibility/reproducibility_manifest.json`.
Đây là tái tạo CSV từ saved predictions, không tái lập training từ đầu.
"""


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    v6 = json.loads((ROOT / "experiments/deep_optimization/optimal_v6/final_manifest.json").read_text(encoding="utf-8"))
    v7 = json.loads((ROOT / "experiments/deep_optimization/optimal_v7/final_manifest.json").read_text(encoding="utf-8"))
    expected = {}
    for entry in (*v6["artifacts"], *v7["artifacts"]):
        old = expected.setdefault(entry["path"], entry["sha256"])
        if old != entry["sha256"]:
            raise ValueError(f"Conflicting manifest hashes: {entry['path']}")
    for path, value in ((v6["ebm_reused_artifact"], v6["ebm_reused_sha256"]),
                        (v6["reused_artifact"], v6["reused_sha256"])):
        old = expected.setdefault(path, value)
        if old != value:
            raise ValueError(f"Conflicting reused artifact hash: {path}")
    entries = []
    for relative in sorted(set(expected) | set(SUPPORT)):
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        size = source.stat().st_size
        actual = sha256(source)
        if relative in expected and actual != expected[relative]:
            raise ValueError(f"Manifest SHA-256 mismatch: {relative}")
        entries.append({"path": relative, "bytes": size, "sha256": actual,
                        "role": "artifact" if relative in expected else "support"})
    assert sum(e["role"] == "artifact" for e in entries) == 52
    manifest = {
        "format": "fin04-v6-v7-handoff-v1",
        "restore_root": "repository root; keep each relative path unchanged",
        "submission_sha256": {"v6": v6["submission"]["sha256"], "v7": v7["submission"]["sha256"]},
        "artifact_count": 52,
        "artifact_bytes": sum(e["bytes"] for e in entries if e["role"] == "artifact"),
        "files": entries,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = OUT / "v6_v7_artifact_bundle.zip"
    OUT.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(archive)
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for entry in entries:
            bundle.write(ROOT / entry["path"], entry["path"])
        bundle.write(MANIFEST, "experiments/reproducibility/fin04_bundle_manifest.json")
        bundle.writestr("RESTORE_FIN04.md", RESTORE.encode("utf-8"))
    print(json.dumps({"archive": str(archive.relative_to(ROOT)), "bytes": archive.stat().st_size,
                      "sha256": sha256(archive), "artifacts": 52, "files": len(entries) + 2}))


if __name__ == "__main__":
    main()
