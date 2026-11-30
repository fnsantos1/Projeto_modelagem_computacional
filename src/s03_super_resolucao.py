"""Etapa 3 — Super-resolução (opcional) mantendo vínculo original ↔ ampliada.

Gera, para os mesmos quadros, duas versões ampliadas:
  * bicubica  (linha de base: só interpola, não "inventa" detalhe)
  * fsrcnn/espcn (rede de SR do OpenCV dnn_superres)
Assim a comparação "com vs. sem SR" separa o efeito do aumento de tamanho do efeito da rede.
Também salva um mapa de diferença |SR - bicúbica| para inspecionar bordas/texturas artificiais.

Modelos .pb: https://github.com/Saafke/FSRCNN_Tensorflow/tree/master/models
             https://github.com/fannymonori/TF-ESPCN/tree/master/export
Uso:  python src/s03_super_resolucao.py --video VIDEO_ID
Saída: dados/sr/<metodo>_x<fator>/<video_id>/*.png e vinculos.csv
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from comum import RAIZ, caminho, carregar_config, sha256_arquivo


def criar_sr(metodo: str, fator: int, modelo_pb: str):
    if metodo == "bicubico":
        return None
    sr = cv2.dnn_superres.DnnSuperResImpl_create()  # requer opencv-contrib-python
    sr.readModel(str(RAIZ / modelo_pb))
    sr.setModel(metodo, fator)
    return sr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    args = ap.parse_args()
    cfg = carregar_config()
    c = cfg["super_resolucao"]
    fator, metodo = c["fator"], c["metodo"]
    sr = criar_sr(metodo, fator, c["modelo_pb"])

    origem = caminho(cfg, "quadros") / args.video
    base = caminho(cfg, "sr")
    d_bic = base / f"bicubico_x{fator}" / args.video
    d_sr = base / f"{metodo}_x{fator}" / args.video
    d_diff = base / f"diff_{metodo}_x{fator}" / args.video
    for d in (d_bic, d_sr) + ((d_diff,) if sr is not None else ()):
        d.mkdir(parents=True, exist_ok=True)

    vinc = []
    for img_p in sorted(origem.glob("*.png")):
        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]
        if min(h, w) >= c["aplicar_se_lado_menor_px"]:
            continue
        bic = cv2.resize(img, (w * fator, h * fator), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(d_bic / img_p.name), bic)
        linha = {"original": str(img_p.relative_to(RAIZ)), "sha256_original": sha256_arquivo(img_p),
                 "bicubico": str((d_bic / img_p.name).relative_to(RAIZ)), "fator": fator}
        if sr is not None:
            ampl = sr.upsample(img)
            cv2.imwrite(str(d_sr / img_p.name), ampl)
            diff = cv2.absdiff(ampl, bic).mean(axis=2)
            cv2.imwrite(str(d_diff / img_p.name),
                        cv2.applyColorMap(np.clip(diff * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO))
            linha |= {"sr": str((d_sr / img_p.name).relative_to(RAIZ)), "metodo": metodo,
                      "diff_media": float(diff.mean()), "diff_p99": float(np.percentile(diff, 99))}
        vinc.append(linha)
    pd.DataFrame(vinc).to_csv(d_sr / "vinculos.csv", index=False)
    print(f"{len(vinc)} quadros ampliados (x{fator}, {metodo})")
    # Rótulos YOLO são normalizados (0–1): valem sem alteração para a imagem ampliada.


if __name__ == "__main__":
    main()
