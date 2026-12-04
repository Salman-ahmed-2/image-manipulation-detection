from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
import pytest

from config import Config
from scripts import finetune_local


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def _write_dataset_zip(
    path: Path,
    folder_names: tuple[str, str],
    prefix: str,
    color_offset: int,
) -> None:
    with ZipFile(path, "w") as archive:
        for label, folder_name in enumerate(folder_names):
            for index in range(10):
                color = (
                    index + label * 80 + color_offset,
                    index + label * 70 + color_offset,
                    index + label * 60 + color_offset,
                )
                archive.writestr(
                    f"{prefix}/{folder_name}/{label}_{index}.png",
                    _png_bytes(color),
                )


def test_prepare_inputs_extracts_dataset_archives_from_artifacts_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    datasets_dir = artifacts_dir / "dataset"
    datasets_dir.mkdir(parents=True)

    _write_dataset_zip(
        datasets_dir / "archive (4).zip",
        ("Real faces", "Fake faces"),
        "archive (4)",
        0,
    )
    _write_dataset_zip(
        datasets_dir / "archive (5).zip",
        ("face_real", "face_fake"),
        "archive (5)/real_fake_dataset",
        20,
    )
    with ZipFile(datasets_dir / "ai_vs_real_vit_artifact_v7.zip", "w") as archive:
        archive.writestr("huggingface_vit/config.json", "{}")
    with ZipFile(datasets_dir / "casia_cnn_v2.zip", "w") as archive:
        archive.writestr(
            "casia_cnn_v2/casia_manipulation_cnn_imd2020_finetuned_best.keras",
            "checkpoint",
        )

    monkeypatch.setattr(Config, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(
        Config,
        "HUGGINGFACE_FINETUNED_MODEL_DIR",
        artifacts_dir / "cifake" / "ai_vs_real_artifact_v7" / "huggingface_vit",
    )
    monkeypatch.setattr(
        Config,
        "MANIPULATION_MODEL_DIR",
        artifacts_dir / "manipulation" / "casia_cnn_v3",
    )
    monkeypatch.setattr(
        Config,
        "MODEL_PATH_MANIPULATION_CNN_V2",
        artifacts_dir
        / "manipulation"
        / "casia_cnn_v2"
        / "casia_manipulation_cnn_imd2020_finetuned_best.keras",
    )

    finetune_local.prepare_inputs_from_zips()

    roots = [datasets_dir / "archive (4)", datasets_dir / "archive (5)"]
    train_df, val_df, test_df = finetune_local.collect_and_split_dataset(
        roots, max_per_class=None
    )
    assert len(train_df) + len(val_df) + len(test_df) == 40
    assert set(train_df["label"]) == {0, 1}
    assert Config.MODEL_PATH_MANIPULATION_CNN_V2.read_text() == "checkpoint"

    read_paths: list[Path] = []
    original_read_bytes = Path.read_bytes

    def track_read_bytes(path: Path) -> bytes:
        read_paths.append(path)
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", track_read_bytes)
    train_df, val_df, test_df = finetune_local.collect_and_split_dataset(
        roots, max_per_class=10
    )
    assert len(train_df) + len(val_df) + len(test_df) == 20
    assert len(read_paths) == 20


def test_configure_tensorflow_gpu_fails_when_gpu_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        finetune_local.tf.config,
        "list_physical_devices",
        lambda device_type: [],
    )

    with pytest.raises(RuntimeError, match="TensorFlow cannot see a GPU"):
        finetune_local._configure_tensorflow_gpu(require_gpu=True)


def test_prepare_inputs_supports_plural_datasets_dir_and_partial_vit_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifacts_dir = tmp_path / "artifacts"
    datasets_dir = artifacts_dir / "datasets"
    datasets_dir.mkdir(parents=True)
    vit_dir = artifacts_dir / "cifake" / "ai_vs_real_artifact_v7" / "huggingface_vit"
    vit_dir.mkdir(parents=True)
    (vit_dir / "config.json").write_text("{}", encoding="utf-8")

    with ZipFile(datasets_dir / "ai_vs_real_vit_artifact_v7.zip", "w") as archive:
        archive.writestr("huggingface_vit/config.json", "{}")
        archive.writestr("huggingface_vit/model.safetensors", "weights")

    monkeypatch.setattr(Config, "ARTIFACTS_DIR", artifacts_dir)
    monkeypatch.setattr(Config, "HUGGINGFACE_FINETUNED_MODEL_DIR", vit_dir)
    monkeypatch.setattr(
        Config,
        "MANIPULATION_MODEL_DIR",
        artifacts_dir / "manipulation" / "casia_cnn_v3",
    )
    monkeypatch.setattr(
        Config,
        "MODEL_PATH_MANIPULATION_CNN_V2",
        artifacts_dir
        / "manipulation"
        / "casia_cnn_v2"
        / "casia_manipulation_cnn_imd2020_finetuned_best.keras",
    )

    resolved = finetune_local.prepare_inputs_from_zips()

    assert resolved == datasets_dir
    assert (vit_dir / "model.safetensors").read_text(encoding="utf-8") == "weights"
