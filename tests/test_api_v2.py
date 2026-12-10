import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from api import main, store, worker
from api.image_downloader import ImageDownloadError
from predict import PlantDiseasePredictor
from similarity_demo import build_crop_indexes, checkpoint_sha256


def test_predictor_batches_images_and_reuses_features():
    class Model:
        def forward_features(self, inputs):
            assert inputs.shape == (2, 1)
            self.calls += 1
            return inputs

        def forward_head(self, features, pre_logits=False):
            return features if pre_logits else torch.cat((features, -features), dim=1)

        calls = 0

    predictor = PlantDiseasePredictor.__new__(PlantDiseasePredictor)
    predictor.model = Model()
    predictor.device = "cpu"
    predictor.classes_dict = {"0": "Rust", "1": "Anthracnose"}
    predictor.transform = lambda image: torch.tensor([image.getpixel((0, 0))[0] - 1.0])
    images = [Image.new("RGB", (1, 1), (value, 0, 0)) for value in (2, 0)]

    results = predictor.infer_batch(images, include_embeddings=True)

    assert predictor.model.calls == 1
    assert [scores[0][0] for scores, _ in results] == ["Rust", "Anthracnose"]
    assert [embedding.tolist() for _, embedding in results] == [[1.0], [-1.0]]


def test_versions_preserve_photo_order_or_average_by_endpoint(tmp_path, monkeypatch):
    class Predictor:
        model_path = tmp_path / "model.pth"

        def infer_batch(self, paths, *, include_embeddings):
            assert len(paths) == 2
            rust = [("Rust", 90.0), ("Anthracnose", 10.0)]
            anthracnose = [("Anthracnose", 85.0), ("Rust", 15.0)]
            feature = np.array([1, 0], dtype=np.float32) if include_embeddings else None
            return [(rust, feature), (anthracnose, feature)]

    Predictor.model_path.write_bytes(b"model version")
    data_root = tmp_path / "datasets"
    data_dir = data_root / "annona" / "v1"
    classes = ["Rust", "Anthracnose"]
    for label, color in zip(classes, ("green", "blue"), strict=True):
        folder = data_dir / "train" / label
        folder.mkdir(parents=True)
        Image.new("RGB", (16, 16), color).save(folder / f"{label}.jpg")
    duplicate = data_dir / "train" / "Rust" / "duplicate.jpg"
    Image.new("RGB", (16, 16), "red").save(duplicate)
    Image.new("RGB", (16, 16), "orange").save(duplicate.with_name("another.jpg"))
    Image.new("RGB", (16, 16), "purple").save(duplicate.with_name("fallback.jpg"))
    features = {
        "duplicate.jpg": [1, 0], "Rust.jpg": [4, 1], "another.jpg": [1, 1],
        "fallback.jpg": [0, 1], "Anthracnose.jpg": [1, 0],
    }
    index_root = tmp_path / "faiss"
    build_crop_indexes(
        "annona", data_dir, index_root / "annona", classes,
        checkpoint_sha256(Predictor.model_path),
        lambda path: np.array(features[path.name]),
    )

    async def download(images, target_directory, progress_callback=None):
        if any("bad.jpg" in image["image_url"] for image in images):
            raise ImageDownloadError("IMAGE_DOWNLOAD_FAILED", "could not download")
        target_directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for i, image in enumerate(images):
            path = target_directory / f"upload-{i}.jpg"
            if image["image_url"].endswith("third.jpg"):
                path.write_bytes(duplicate.read_bytes())
            else:
                Image.new("RGB", (16, 16), "yellow").save(path)
            paths.append(path)
        return paths

    monkeypatch.setattr(store, "DB_PATH", tmp_path / "tasks.db")
    monkeypatch.setattr(main, "load_predictor", Predictor)
    monkeypatch.setattr(main, "check_artifacts", lambda plant: None)
    monkeypatch.setattr(worker, "download_images", download)
    monkeypatch.setenv("ACADEMY_API_TOKEN", "test-token")
    monkeypatch.setenv("FRUIT_FAISS_INDEX_ROOT", str(index_root))
    monkeypatch.setenv("FRUIT_FAISS_DATA_ROOT", str(data_root))
    auth = {"Authorization": "Bearer test-token"}
    expires = (datetime.now(timezone.utc) + timedelta(minutes=5)).isoformat()
    body = {
        "platform_task_id": "multi",
        "task": {"academy_type": "plant_diagnosis", "plant": "annona"},
        "images": [
            {"image_url": f"https://example.com/{name}.jpg", "mime_type": "image/jpeg",
             "expires_at": expires}
            for name in ("first", "bad", "third")
        ],
    }

    def wait_for_result(client, version, task_id):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            data = client.get(f"/v{version}/tasks/{task_id}", headers=auth).json()
            if data["status"] in {"SUCCEEDED", "FAILED"}:
                return data
            time.sleep(0.02)
        raise AssertionError(f"任務 {task_id} 未完成")

    with TestClient(main.app) as client:
        response = client.post("/v2/tasks", json=body, headers=auth)
        assert response.status_code == 200
        task_id = response.json()["task_id"]
        assert client.post("/v2/tasks", json=body, headers=auth).json()["task_id"] == task_id
        assert client.post("/v1/tasks", json=body, headers=auth).status_code == 409
        assert client.get(f"/v1/tasks/{task_id}", headers=auth).status_code == 404
        data = wait_for_result(client, 2, task_id)
        assert data["status"] == "SUCCEEDED", data
        results = data["result"]["results"]
        assert [row["image_index"] for row in results] == [1, 2, 3]
        assert [row["status"] for row in results] == ["SUCCEEDED", "FAILED", "SUCCEEDED"]
        assert results[0]["diagnosis"]["raw_output"]["model_label"] == "Rust"
        assert results[2]["diagnosis"]["raw_output"]["model_label"] == "Anthracnose"
        assert [hit["filename"] for hit in results[0]["similar_images"]] == [
            "Rust.jpg", "another.jpg", "fallback.jpg",
        ]
        thumbnail = results[0]["similar_images"][0]
        assert thumbnail["image_url"].startswith("/v2/tasks/")
        assert str(tmp_path) not in json.dumps(data, ensure_ascii=False)
        assert "relative_path" not in thumbnail
        assert client.get(thumbnail["image_url"]).status_code == 401
        image = client.get(thumbnail["image_url"], headers=auth)
        assert image.status_code == 200
        assert image.headers["content-type"].startswith("image/jpeg")

        legacy_body = {
            **body, "platform_task_id": "legacy-multi", "images": [body["images"][0], body["images"][2]],
        }
        legacy = client.post("/v1/tasks", json=legacy_body, headers=auth)
        assert legacy.status_code == 200
        legacy_id = legacy.json()["task_id"]
        legacy_result = wait_for_result(client, 1, legacy_id)["result"]
        assert legacy_result["schema_version"] == "academy_model_result.v1"
        assert legacy_result["raw_output"] == {"model_label": "Rust", "model_score": 0.525}
        assert "results" not in legacy_result
        assert legacy_result["similarity_status"] == "SUCCEEDED"
        assert legacy_result["reference_image_index"] == 1
        assert legacy_result["timings"]["faiss_seconds"] >= 0
        assert [hit["filename"] for hit in legacy_result["similar_images"]] == [
            "Rust.jpg", "another.jpg", "fallback.jpg",
        ]
        combined_thumbnail = legacy_result["similar_images"][0]
        assert "relative_path" not in combined_thumbnail
        assert combined_thumbnail["image_url"] == f"/v1/tasks/{legacy_id}/references/1"
        assert client.get(combined_thumbnail["image_url"]).status_code == 401
        assert client.get(combined_thumbnail["image_url"], headers=auth).status_code == 200

        for version in (1, 2):
            strict_body = {
                **legacy_body, "platform_task_id": f"strict-v{version}", "confidence_threshold": 95,
            }
            response = client.post(f"/v{version}/tasks", json=strict_body, headers=auth)
            assert response.status_code == 200
            result = wait_for_result(client, version, response.json()["task_id"])["result"]
            items = result["results"] if version == 2 else [result]
            for item in items:
                assert item.get("diagnosis", item)["need_more_info"]
                assert item["similarity_status"] == "SKIPPED"
                assert not item["similar_images"]
            assert result["timings"]["faiss_seconds"] is None

        invalid = client.post("/v1/tasks", json={**body, "confidence_threshold": 101}, headers=auth)
        assert invalid.status_code == 400
