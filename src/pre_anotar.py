"""Pré-anotação com SAM2 a partir de PONTOS na pluma (antes de existir um detector treinado).

Você indica um ou mais pontos que estão SEMPRE na pluma (ex.: logo acima da chaminé) e,
opcionalmente, pontos que NUNCA são pluma (ex.: uma nuvem). O SAM2 propõe uma máscara por quadro.

ATENÇÃO: isto é uma PROPOSTA. As saídas vão para dados/anotacoes/<video>/pre_anotacao/ e só viram
rótulos de treino depois de revisadas (abra as caixas no CVAT/Label Studio, corrija e exporte em
formato YOLO para dados/anotacoes/<video>/). Treinar direto com elas e avaliar contra elas mediria
o SAM contra ele mesmo.

Uso:
  python src/pre_anotar.py --video V --pos 0.70,0.86 [--pos 0.62,0.70] [--neg 0.15,0.30]
  (coordenadas normalizadas 0–1: x da esquerda, y de cima)
Saída: pre_anotacao/{labels/*.txt, mascaras/*.png, overlays/*.jpg, folha_contato.jpg, resumo.csv}
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from atributos import atributos_mascara, limpar_mascara
from comum import caminho, carregar_config


def par(s: str) -> tuple[float, float]:
    x, y = (float(v) for v in s.split(","))
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise argparse.ArgumentTypeError("use coordenadas normalizadas entre 0 e 1")
    return x, y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--pos", type=par, action="append", required=True, help="ponto na pluma, x,y em 0–1")
    ap.add_argument("--neg", type=par, action="append", default=[], help="ponto que NÃO é pluma")
    ap.add_argument("--modelo", default=None, help="padrão: sam.modelo do config.yaml")
    args = ap.parse_args()

    from ultralytics import SAM
    cfg = carregar_config()
    sam = SAM(args.modelo or cfg["sam"]["modelo"])
    pasta_q = caminho(cfg, "quadros") / args.video
    saida = caminho(cfg, "anotacoes") / args.video / "pre_anotacao"
    for sub in ("labels", "mascaras", "overlays"):
        (saida / sub).mkdir(parents=True, exist_ok=True)

    imgs = sorted(pasta_q.glob("*.png"))
    linhas, miniaturas = [], []
    for k, img_p in enumerate(imgs):
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        pts = [[x * w, y * h] for x, y in args.pos + args.neg]
        lab = [1] * len(args.pos) + [0] * len(args.neg)
        r = sam.predict(img, points=[pts], labels=[lab], verbose=False)[0]
        mask = None
        if r.masks is not None and len(r.masks.data):
            mask = limpar_mascara(r.masks.data[0].cpu().numpy()) > 0
        att = atributos_mascara(mask) if mask is not None else None
        if att is None:
            linhas.append({"quadro": img_p.name, "mascara": False})
            continue
        x0, y0, x1, y1 = att["bbox"]
        (saida / "labels" / f"{img_p.stem}.txt").write_text(
            f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0 + 1) / w:.6f} {(y1 - y0 + 1) / h:.6f}\n")
        cv2.imwrite(str(saida / "mascaras" / img_p.name), mask.astype(np.uint8) * 255)
        ov = img.copy()
        ov[mask] = (0.45 * ov[mask] + 0.55 * np.array([40, 110, 230])).astype(np.uint8)
        cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 200, 255), 4)
        for (px, py), l in zip(pts, lab):
            cv2.circle(ov, (int(px), int(py)), 14, (0, 255, 0) if l else (0, 0, 255), -1)
        cv2.imwrite(str(saida / "overlays" / f"{img_p.stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if k % max(1, len(imgs) // 12) == 0 and len(miniaturas) < 12:
            mini = cv2.resize(ov, (640, round(640 * h / w)))
            cv2.putText(mini, img_p.stem[-6:], (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
            miniaturas.append(mini)
        linhas.append({"quadro": img_p.name, "mascara": True, "area_px": att["area_px"],
                       "frac_imagem": att["frac_imagem"], "cx": att["cx"], "cy": att["cy"]})
    while len(miniaturas) % 3:
        miniaturas.append(np.zeros_like(miniaturas[0]))
    folha = np.vstack([np.hstack(miniaturas[i:i + 3]) for i in range(0, len(miniaturas), 3)])
    cv2.imwrite(str(saida / "folha_contato.jpg"), folha, [cv2.IMWRITE_JPEG_QUALITY, 85])
    df = pd.DataFrame(linhas)
    df.to_csv(saida / "resumo.csv", index=False)
    print(f"{int(df['mascara'].sum())}/{len(df)} quadros com máscara proposta -> {saida}")
    print("REVISE antes de usar: abra overlays/ ou folha_contato.jpg; corrija no CVAT/Label Studio.")


if __name__ == "__main__":
    main()
