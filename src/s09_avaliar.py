"""Etapa 9 — Avaliação: detecção (YOLO) e segmentação (IoU/Dice), com e sem super-resolução.

Uso:
  python src/s09_avaliar.py deteccao --pesos best.pt --dados dados/yolo/dataset.yaml
  python src/s09_avaliar.py segmentacao --video VID --fonte quadros
      (compara máscaras de resultados/<video>/mascaras com dados/anotacoes/<video>/mascaras_revisadas)
  python src/s09_avaliar.py comparar_sr --pesos best.pt --video VID --metodo fsrcnn_x2
      (mesmos quadros: original vs bicúbico vs SR; relata detecção e confiança média)

Sempre reporte em conjunto de TESTE, separado por condição (iluminação, distância, fundo).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from comum import RAIZ, carregar_config


def dice(a, b) -> float:
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else 1.0


def segmentacao(args, cfg) -> None:
    from atributos import iou_mascaras
    auto = RAIZ / "resultados" / args.video / "mascaras"
    ref = RAIZ / cfg["caminhos"]["anotacoes"] / args.video / "mascaras_revisadas"
    linhas = []
    for r in sorted(ref.glob("*.png")):
        mr = cv2.imread(str(r), 0)
        a = auto / f"mask_auto_{r.name}"   # NUNCA mask_*: essa já é a revisada quando existe
        ma = cv2.imread(str(a), 0) if a.exists() else np.zeros_like(mr)  # sem detecção = erro total
        linhas.append({"quadro": r.name, "detectou": a.exists(),
                       "iou": iou_mascaras(ma, mr), "dice": dice(ma, mr)})
    df = pd.DataFrame(linhas)
    df.to_csv(RAIZ / "resultados" / args.video / "avaliacao_segmentacao.csv", index=False)
    if df.empty:
        raise SystemExit(f"Nenhuma máscara revisada em {ref}")
    print(df[["iou", "dice"]].describe().loc[["count", "mean", "std", "min"]])
    print(f"quadros revisados sem detecção automática: {int((~df['detectou']).sum())}")


def comparar_sr(args, cfg) -> None:
    from ultralytics import YOLO
    det = YOLO(str(RAIZ / args.pesos))
    variantes = {"original": RAIZ / "dados/quadros" / args.video,
                 "bicubico": RAIZ / "dados/sr" / f"bicubico_x{args.metodo.split('_x')[1]}" / args.video,
                 "sr": RAIZ / "dados/sr" / args.metodo / args.video}
    comuns = set.intersection(*({p.name for p in v.glob("*.png")} for v in variantes.values()))
    if not comuns:
        raise SystemExit("Nenhum quadro em comum: rode s03 (veja aplicar_se_lado_menor_px).")
    linhas = []
    for nome, pasta in variantes.items():
        for img in sorted(pasta / n for n in comuns):
            r = det.predict(str(img), conf=cfg["yolo"]["conf_inferencia"], verbose=False)[0]
            linhas.append({"variante": nome, "quadro": img.name, "detectou": len(r.boxes) > 0,
                           "conf_max": float(r.boxes.conf.max()) if len(r.boxes) else 0.0})
    df = pd.DataFrame(linhas)
    df.to_csv(RAIZ / "resultados" / args.video / "comparacao_sr.csv", index=False)
    print(f"{len(comuns)} quadros em comum")
    print(df.groupby("variante")[["detectou", "conf_max"]].mean())
    # Com rótulos: rode s02 --fonte sr/<metodo> e s09 deteccao em cada dataset para mAP comparável.


def deteccao(args, cfg) -> None:
    from ultralytics import YOLO
    modelo = YOLO(str(RAIZ / args.pesos))
    # usa o imgsz com que o peso foi TREINADO (gravado no .pt), não o do config atual
    imgsz = modelo.ckpt.get("train_args", {}).get("imgsz", cfg["yolo"]["imgsz"])
    m = modelo.val(data=str(RAIZ / args.dados), split="test", imgsz=imgsz, plots=True)
    print({"imgsz": imgsz, "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map),
           "P": float(m.box.mp), "R": float(m.box.mr)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["deteccao", "segmentacao", "comparar_sr"])
    ap.add_argument("--pesos"); ap.add_argument("--dados", default="dados/yolo/dataset.yaml")
    ap.add_argument("--video"); ap.add_argument("--fonte", default="quadros")
    ap.add_argument("--metodo", default="fsrcnn_x2")
    a = ap.parse_args()
    cfg = carregar_config()
    {"deteccao": deteccao, "segmentacao": segmentacao, "comparar_sr": comparar_sr}[a.modo](a, cfg)


if __name__ == "__main__":
    main()
