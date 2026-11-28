"""Testes do adaptador YOLO sem baixar pesos nem depender de Ultralytics."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from ot128.yolo import Detection2D, UltralyticsDetector, to_ultralytics_bgr  # noqa: E402


class FakeBoxes:
    def __init__(self):
        self.xyxy = np.array([
            [-5.0, 2.0, 120.0, 90.0],  # valida, deve ser recortada a 100x80
            [30.0, 30.0, 30.0, 50.0],  # degenerada
            [1.0, 1.0, 5.0, 5.0],      # abaixo da confianca
            [np.nan, 0.0, 5.0, 5.0],   # invalida
        ])
        self.conf = np.array([0.91, 0.8, 0.1, 0.99])
        self.cls = np.array([2.0, 0.0, 1.0, 1.0])


class FakeResult:
    boxes = FakeBoxes()
    names = {0: "person", 1: "bicycle", 2: "car"}


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return [FakeResult()]


def test_detection_validation_and_serialization():
    det = Detection2D(3, 2, "car", 0.75, (1, 2, 11, 12), 123)
    assert det.as_dict() == {
        "detection_id": 3,
        "class_id": 2,
        "class_name": "car",
        "confidence": 0.75,
        "bbox_xyxy": [1.0, 2.0, 11.0, 12.0],
        "image_timestamp_ns": 123,
    }
    with pytest.raises(ValueError):
        Detection2D(0, 0, "bad", 1.1, (0, 0, 1, 1))
    with pytest.raises(ValueError):
        Detection2D(0, 0, "bad", 0.5, (2, 0, 1, 1))
    with pytest.raises(ValueError):
        Detection2D(0.5, 0, "bad", 0.5, (0, 0, 1, 1))


def test_detector_normalizes_clips_and_filters_results():
    model = FakeModel()
    detector = UltralyticsDetector(model, confidence=0.25, iou=0.6, device="cuda:0", classes=[0, 2])
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    detections = detector.predict(image, color_order="bgr", timestamp_ns=456)

    assert len(detections) == 1
    assert detections[0].class_name == "car"
    assert detections[0].bbox_xyxy == (0.0, 2.0, 100.0, 80.0)
    assert detections[0].image_timestamp_ns == 456
    np.testing.assert_array_equal(model.kwargs["source"], image)
    assert model.kwargs["conf"] == 0.25
    assert model.kwargs["iou"] == 0.6
    assert model.kwargs["device"] == "cuda:0"
    assert model.kwargs["classes"] == [0, 2]
    assert model.kwargs["verbose"] is False


def test_detector_handles_empty_results_and_rejects_bad_images():
    model = FakeModel()
    model.predict = lambda **_: []
    detector = UltralyticsDetector(model)
    assert detector.predict(np.zeros((10, 20, 3), np.uint8), color_order="bgr") == []
    with pytest.raises(ValueError):
        detector.predict(np.empty((0, 20, 3), np.uint8), color_order="bgr")


# --- Ordem de cores (regressão: o exemplo 12 entregava RGB ao Ultralytics, que assume BGR) ---

def _distinct_channel_image(order: str) -> np.ndarray:
    """Pixel com R=10, G=20, B=30 (e A=255) na ordem pedida — cada canal tem valor único."""
    values = {"r": 10, "g": 20, "b": 30, "a": 255}
    return np.tile(np.array([values[c] for c in order], np.uint8), (4, 5, 1))


@pytest.mark.parametrize("order", ["rgb", "bgr", "rgba", "bgra"])
def test_model_always_receives_bgr_regardless_of_declared_order(order):
    model = FakeModel()
    UltralyticsDetector(model).predict(_distinct_channel_image(order), color_order=order)
    src = model.kwargs["source"]
    assert src.shape == (4, 5, 3) and src.flags["C_CONTIGUOUS"]
    # B=30, G=20, R=10: se a inversão voltasse, o canal 0 teria 10 (vermelho) em vez de 30.
    assert src[0, 0].tolist() == [30, 20, 10]


def test_color_order_is_mandatory_and_validated():
    detector = UltralyticsDetector(FakeModel())
    img = _distinct_channel_image("rgb")
    with pytest.raises(TypeError):
        detector.predict(img)                                   # sem color_order
    with pytest.raises(ValueError):
        detector.predict(img, color_order="bgra")               # 3 canais declarados como 4
    with pytest.raises(ValueError):
        detector.predict(img, color_order="xyz")
    with pytest.raises(ValueError):
        detector.predict(img.astype(np.float32), color_order="rgb")   # escala 0-1 seria lida errada
    gray = np.full((4, 5), 7, np.uint8)
    assert to_ultralytics_bgr(gray, "gray").shape == (4, 5)


def test_conversion_matches_ultralytics_own_loader():
    """Oráculo independente: o próprio Ultralytics converte PIL (RGB) para BGR e trata arrays como BGR/BGRA."""
    pytest.importorskip("ultralytics")
    from PIL import Image
    from ultralytics.data import loaders
    check = getattr(getattr(loaders, "LoadPilAndNumpy", None), "_single_check", None)
    if check is None:
        pytest.skip("API interna do Ultralytics mudou; rever o contrato de cores")
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (6, 7, 3), dtype=np.uint8)
    ours = to_ultralytics_bgr(rgb, "rgb")
    np.testing.assert_array_equal(ours, check(Image.fromarray(rgb), 3))   # mesmo BGR que o caminho PIL
    np.testing.assert_array_equal(check(ours, 3), ours)                    # array BGR passa inalterado
    bgra = np.dstack([ours, np.full((6, 7), 255, np.uint8)])
    np.testing.assert_array_equal(to_ultralytics_bgr(bgra, "bgra"), check(bgra, 3))   # caso ZED (BGRA)
    assert not np.array_equal(check(rgb, 3), ours)       # entregar RGB cru produziria cores trocadas
