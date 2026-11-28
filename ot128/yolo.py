"""Adaptador pequeno e testavel para deteccoes 2D produzidas pelo Ultralytics YOLO.

O modulo nao importa ``ultralytics`` ao carregar o pacote ``ot128``. Isso mantem as
ferramentas do LiDAR utilizaveis em maquinas sem a pilha de visao; a dependencia so
e exigida ao construir :class:`UltralyticsDetector` a partir de um caminho de pesos.

As caixas seguem a convencao ``(x1, y1, x2, y2)`` com limite superior exclusivo,
adequada para recortar arrays NumPy com ``image[y1:y2, x1:x2]``.

Ordem de cores: o Ultralytics trata arrays NumPy coloridos como **BGR** (convencao
OpenCV; ver ``ultralytics.data.loaders.LoadPilAndNumpy._single_check``). Imagens do PIL
chegam em RGB e as da ZED SDK em BGRA. Por isso ``UltralyticsDetector.predict`` exige
``color_order`` explicito e sempre entrega BGR (ou cinza) contiguo ao modelo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _nonnegative_integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} deve ser um inteiro nao negativo")
    try:
        converted = int(value)  # type: ignore[arg-type]
        exact = bool(converted == value)
    except (TypeError, ValueError, OverflowError):
        exact = False
        converted = -1
    if not exact or converted < 0:
        raise ValueError(f"{name} deve ser um inteiro nao negativo")
    return converted


@dataclass(frozen=True)
class Detection2D:
    """Uma deteccao YOLO normalizada para o restante do pipeline.

    ``detection_id`` identifica apenas a deteccao dentro do quadro. Rastreamento entre
    quadros deve atribuir um identificador de objeto separado.
    """

    detection_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    image_timestamp_ns: int = 0

    def __post_init__(self) -> None:
        box = tuple(float(v) for v in self.bbox_xyxy)
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("bbox_xyxy deve conter quatro valores finitos")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("bbox_xyxy deve satisfazer x2>x1 e y2>y1")
        confidence = float(self.confidence)
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence deve estar no intervalo [0, 1]")
        detection_id = _nonnegative_integer(self.detection_id, "detection_id")
        class_id = _nonnegative_integer(self.class_id, "class_id")
        timestamp = _nonnegative_integer(self.image_timestamp_ns, "image_timestamp_ns")
        object.__setattr__(self, "bbox_xyxy", box)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "detection_id", detection_id)
        object.__setattr__(self, "class_id", class_id)
        object.__setattr__(self, "image_timestamp_ns", timestamp)

    def as_dict(self) -> dict[str, object]:
        return {
            "detection_id": int(self.detection_id),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox_xyxy),
            "image_timestamp_ns": int(self.image_timestamp_ns),
        }


def _numpy(value: Any) -> np.ndarray:
    """Converte tensor Torch/Ultralytics ou array sem manter referencia a GPU."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


COLOR_ORDERS = ("bgr", "rgb", "bgra", "rgba", "gray")


def to_ultralytics_bgr(image: np.ndarray, color_order: str) -> np.ndarray:
    """Converte ``image`` para o formato que o Ultralytics espera de arrays NumPy.

    ``color_order`` descreve a imagem recebida: ``"bgr"`` (OpenCV), ``"rgb"`` (PIL,
    matplotlib), ``"bgra"`` (ZED SDK ``retrieve_image``), ``"rgba"`` ou ``"gray"``.
    Retorna uint8 contiguo ``(H, W, 3)`` em BGR, ou ``(H, W)`` para cinza. Canais
    incompativeis com a ordem declarada geram erro em vez de uma conversao silenciosa.
    """
    if color_order not in COLOR_ORDERS:
        raise ValueError(f"color_order deve ser um de {COLOR_ORDERS}, recebido {color_order!r}")
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError(f"image deve ser uint8 (0-255); recebido {image.dtype}")
    if image.ndim not in (2, 3) or image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image deve ter forma (H,W) ou (H,W,C) nao vazia")
    channels = 1 if image.ndim == 2 else image.shape[2]
    expected = {"bgr": 3, "rgb": 3, "bgra": 4, "rgba": 4, "gray": 1}[color_order]
    if channels != expected:
        raise ValueError(f"color_order={color_order!r} exige {expected} canal(is); a imagem tem {channels}")
    if color_order == "gray":
        return np.ascontiguousarray(image if image.ndim == 2 else image[..., 0])
    if color_order in ("rgb", "rgba"):
        return np.ascontiguousarray(image[..., 2::-1])     # R,G,B(,A) -> B,G,R
    return np.ascontiguousarray(image[..., :3])             # BGR / BGRA (descarta alfa)


def _class_name(names: Mapping[int, str] | Sequence[str] | None, class_id: int) -> str:
    if isinstance(names, Mapping):
        return str(names.get(class_id, class_id))
    if names is not None and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


class UltralyticsDetector:
    """Executa um modelo Ultralytics e devolve uma interface 2D estavel.

    ``model`` pode ser um caminho/nome de pesos (por exemplo ``yolo11n.pt``) ou um
    objeto ja construido com metodo ``predict``. A segunda forma permite testes e
    injecao de backends sem tornar Ultralytics uma dependencia obrigatoria.
    """

    def __init__(
        self,
        model: str | Path | Any = "yolo11n.pt",
        *,
        confidence: float = 0.25,
        iou: float = 0.70,
        device: str | int | None = None,
        classes: Sequence[int] | None = None,
        max_detections: int = 300,
    ) -> None:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence deve estar no intervalo [0, 1]")
        if not 0.0 <= iou <= 1.0:
            raise ValueError("iou deve estar no intervalo [0, 1]")
        if max_detections <= 0:
            raise ValueError("max_detections deve ser positivo")
        if isinstance(model, (str, Path)):
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Ultralytics nao esta instalado. Instale as dependencias opcionais "
                    "de YOLO antes de usar pesos por caminho."
                ) from exc
            self.model = YOLO(str(model))
            self.model_source = str(model)
        elif hasattr(model, "predict"):
            self.model = model
            self.model_source = type(model).__name__
        else:
            raise TypeError("model deve ser um caminho de pesos ou possuir predict()")
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.device = device
        self.classes = None if classes is None else tuple(int(c) for c in classes)
        self.max_detections = int(max_detections)

    def predict(self, image: np.ndarray, *, color_order: str, timestamp_ns: int = 0) -> list[Detection2D]:
        """Detecta objetos em ``image`` cuja ordem de canais e declarada em ``color_order``.

        ``color_order`` e obrigatorio (ver :func:`to_ultralytics_bgr`): a imagem e
        convertida para BGR antes do modelo, pois o Ultralytics assume BGR em arrays.
        Coordenadas sao recortadas aos limites da imagem. Resultados nao finitos,
        degenerados ou abaixo de ``confidence`` sao descartados defensivamente.
        """
        image = to_ultralytics_bgr(image, color_order)
        timestamp_ns = _nonnegative_integer(timestamp_ns, "timestamp_ns")

        kwargs: dict[str, object] = {
            "source": image,
            "conf": self.confidence,
            "iou": self.iou,
            "max_det": self.max_detections,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        if self.classes is not None:
            kwargs["classes"] = list(self.classes)
        results = self.model.predict(**kwargs)
        if results is None:
            return []
        results = list(results)
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        xyxy = _numpy(getattr(boxes, "xyxy", np.empty((0, 4)))).reshape(-1, 4)
        conf = _numpy(getattr(boxes, "conf", np.empty(0))).reshape(-1)
        class_ids = _numpy(getattr(boxes, "cls", np.empty(0))).reshape(-1)
        if not (len(xyxy) == len(conf) == len(class_ids)):
            raise ValueError("backend YOLO devolveu quantidades inconsistentes de caixas/classes/confidencias")

        names = getattr(result, "names", getattr(self.model, "names", None))
        height, width = image.shape[:2]
        detections: list[Detection2D] = []
        for raw_box, raw_conf, raw_class_id in zip(xyxy, conf, class_ids):
            values = np.r_[raw_box, raw_conf, raw_class_id]
            if not np.isfinite(values).all() or float(raw_conf) < self.confidence:
                continue
            box = np.asarray(raw_box, dtype=float).copy()
            box[[0, 2]] = np.clip(box[[0, 2]], 0.0, float(width))
            box[[1, 3]] = np.clip(box[[1, 3]], 0.0, float(height))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            class_id = int(raw_class_id)
            detections.append(
                Detection2D(
                    detection_id=len(detections),
                    class_id=class_id,
                    class_name=_class_name(names, class_id),
                    confidence=float(raw_conf),
                    bbox_xyxy=tuple(float(v) for v in box),
                    image_timestamp_ns=timestamp_ns,
                )
            )
        return detections


__all__ = ["COLOR_ORDERS", "Detection2D", "UltralyticsDetector", "to_ultralytics_bgr"]
