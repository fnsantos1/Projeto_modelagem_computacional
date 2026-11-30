"""Atributos visuais de uma máscara binária (projeção na imagem, em pixels)."""
from __future__ import annotations

import cv2
import numpy as np


def atributos_mascara(m: np.ndarray) -> dict | None:
    """m: array 2D bool/uint8. Retorna None se a máscara estiver vazia."""
    m = (m > 0).astype(np.uint8)
    area = int(m.sum())
    if area == 0:
        return None
    ys, xs = np.nonzero(m)
    cx, cy = float(xs.mean()), float(ys.mean())
    larg, alt = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
    # Orientação principal via PCA (eixo de maior variância), em graus no sistema da imagem
    # (0° = +x/direita, 90° = +y/baixo). Ambígua por 180° (eixo, não sentido).
    cov = np.cov(np.vstack([xs - cx, ys - cy]))
    autoval, autovet = np.linalg.eigh(cov)
    v = autovet[:, np.argmax(autoval)]
    orient = float(np.degrees(np.arctan2(v[1], v[0])) % 180)
    excent = float(np.sqrt(1 - autoval.min() / autoval.max())) if autoval.max() > 0 else 0.0
    return {"area_px": area, "frac_imagem": area / m.size, "largura_px": larg, "altura_px": alt,
            "razao_larg_alt": larg / alt, "cx": cx, "cy": cy, "orientacao_graus": orient,
            "excentricidade": excent,
            "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))}


def iou_mascaras(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def limpar_mascara(m: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Abertura+fechamento e mantém só o maior componente conexo."""
    m = (m > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, rot, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    return (rot == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
