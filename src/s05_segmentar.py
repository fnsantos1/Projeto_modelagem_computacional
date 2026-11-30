"""Etapa 5 — Detecção YOLO -> máscara SAM (proposta) -> atributos visuais.

As máscaras SÃO PROPOSTAS: revise-as (resultados/<video>/mascaras/overlay_*.jpg),
corrija as ruins e salve a versão validada em dados/anotacoes/<video>/mascaras_revisadas/<quadro>.png.
Se existir máscara revisada, ela tem prioridade sobre a automática.

Uso:  python src/s05_segmentar.py --video VIDEO_ID --pesos experimentos/<id>/yolo/weights/best.pt
Saída: resultados/<video>[_sr_...]/atributos.csv e mascaras/{mask,overlay}_*
Com --fonte sr/... os atributos ficam em pixels da imagem AMPLIADA (img_largura/img_altura registram a escala).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from atributos import atributos_mascara, limpar_mascara
from comum import RAIZ, caminho, carregar_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--pesos", required=True)
    ap.add_argument("--fonte", default="quadros", help="quadros | sr/<metodo>_x<f> (pasta de imagens)")
    args = ap.parse_args()

    from ultralytics import SAM, YOLO
    cfg = carregar_config()
    det, sam = YOLO(str(RAIZ / args.pesos)), SAM(cfg["sam"]["modelo"])
    pasta_q = RAIZ / "dados" / args.fonte / args.video
    quadros = pd.read_csv(caminho(cfg, "quadros") / args.video / "quadros.csv").set_index("quadro")
    sufixo = "" if args.fonte == "quadros" else "_" + args.fonte.replace("/", "_")
    saida = RAIZ / cfg["caminhos"]["resultados"] / f"{args.video}{sufixo}"
    (saida / "mascaras").mkdir(parents=True, exist_ok=True)
    rev = caminho(cfg, "anotacoes") / args.video / "mascaras_revisadas"

    linhas = []
    for img_p in sorted(pasta_q.glob("*.png")):
        img = cv2.imread(str(img_p))
        meta = quadros.loc[img_p.name] if img_p.name in quadros.index else None
        base = {"quadro": img_p.name, "t_utc": None if meta is None else meta["t_utc"],
                "t_rel_s": None if meta is None else meta["t_rel_s"],
                "img_largura": img.shape[1], "img_altura": img.shape[0]}
        # A máscara AUTOMÁTICA é sempre calculada e salva (mask_auto_*), mesmo quando existe revisão:
        # s09 compara auto × revisada. Os atributos usam a revisada quando ela existe.
        auto, conf = None, np.nan
        r = det.predict(img, conf=cfg["yolo"]["conf_inferencia"], verbose=False)[0]
        if len(r.boxes):
            i = int(r.boxes.conf.argmax())
            conf = float(r.boxes.conf[i])
            s = sam.predict(img, bboxes=[r.boxes.xyxy[i].tolist()], verbose=False)[0]
            if s.masks is not None and len(s.masks.data):
                auto = limpar_mascara(s.masks.data[0].cpu().numpy()) > 0
        if auto is not None:
            cv2.imwrite(str(saida / "mascaras" / f"mask_auto_{img_p.name}"), auto.astype(np.uint8) * 255)
        rev_p = rev / img_p.name
        if rev_p.exists():
            mask, origem_mask = cv2.imread(str(rev_p), 0) > 0, "revisada"
        else:
            mask, origem_mask = auto, ("sam_auto" if auto is not None else "ausente")
        att = atributos_mascara(mask) if mask is not None else None
        if att is None:  # sem detecção: registra a lacuna explicitamente (não interpolar)
            linhas.append(base | {"detectado": False, "conf_yolo": conf, "origem_mascara": origem_mask})
            continue
        # Guarda a máscara e o overlay para revisão humana
        cv2.imwrite(str(saida / "mascaras" / f"mask_{img_p.name}"), mask.astype(np.uint8) * 255)
        ov = img.copy()
        ov[mask] = (0.5 * ov[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(str(saida / "mascaras" / f"overlay_{img_p.stem}.jpg"), ov)
        linhas.append(base | {"detectado": True, "conf_yolo": conf, "origem_mascara": origem_mask} | att)
    pd.DataFrame(linhas).to_csv(saida / "atributos.csv", index=False)
    print(f"{len(linhas)} quadros; {sum(l['detectado'] for l in linhas)} com pluma")


if __name__ == "__main__":
    main()
