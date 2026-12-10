"""API 參考照片查詢與縮圖，資料由唯讀目錄提供。"""

import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

from similarity_demo import checkpoint_sha256, search_similar

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def reference_root(plant: str) -> Path:
    data_root = Path(os.getenv("FRUIT_FAISS_DATA_ROOT", str(PROJECT_ROOT / "datasets")))
    return (data_root / plant / "v1").resolve()


@lru_cache(maxsize=8)
def _model_digest(path: Path, mtime_ns: int, size: int) -> str:
    return checkpoint_sha256(path)


def find_references(plant, label, embedding, model_path, *, exclude_fingerprints: frozenset[bytes]) -> list[dict]:
    index_root = Path(os.getenv("FRUIT_FAISS_INDEX_ROOT", str(PROJECT_ROOT / "runtime/faiss")))
    index_dir = index_root / plant
    if not (index_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"找不到 {plant} 的參考索引")

    checkpoint = Path(model_path).resolve()
    stat = checkpoint.stat()
    model_sha = _model_digest(checkpoint, stat.st_mtime_ns, stat.st_size)
    data_root = reference_root(plant)
    hits = search_similar(
        index_dir, plant, label, embedding, model_sha, data_dir_override=data_root,
        exclude_fingerprints=exclude_fingerprints,
    )
    return [
        {
            "filename": hit.path.name,
            "similarity": hit.similarity,
            "relative_path": hit.path.relative_to(data_root).as_posix(),
        }
        for hit in hits
    ]


def load_thumbnail(plant: str, relative_path: str) -> bytes:
    root = reference_root(plant)
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root / "train") or not path.is_file():
        raise FileNotFoundError("參考照片不存在")
    with Image.open(path) as original, BytesIO() as buffer:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((640, 640))
        image.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()
