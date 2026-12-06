"""Etapa 3c — Entrada do YOLO com a diferença em relação ao fundo (realce temporal).

O vapor da chaleira é fino e quase some no fundo escuro; o que o denuncia é a MUDANÇA em relação
ao fundo, que é o que a subtração de fundo (s05b) usa. Este script gera, para cada quadro, uma
imagem de 3 canais que o YOLO consegue ler como uma foto comum:
  B = tons de cinza do quadro original
  G = diferença positiva em relação ao fundo, suavizada (σ = 3 px na largura de trabalho)
  R = valor absoluto da diferença, sem suavizar
O fundo é a mediana dos quadros de TREINO (metadados/divisao.csv), alinhados por ECC; nenhum quadro
de validação ou teste entra no fundo. A diferença é calculada no espaço alinhado e devolvida às
coordenadas originais do quadro, para que os rótulos YOLO continuem valendo.

Uso:
  python src/s03c_entrada_diferenca.py --video CHALEIRA_20261204 --t-ini 17 --t-fim 98
  python src/s02_dividir_dados.py --fonte diferenca
  python src/s04_treinar_yolo.py --dados dados/yolo_diferenca/dataset.yaml --nome chaleira_diferenca
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from comum import RAIZ, caminho, carregar_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t-ini", type=float, default=0.0)
    ap.add_argument("--t-fim", type=float, default=1e9)
    ap.add_argument("--largura", type=int, default=960)
    ap.add_argument("--ganho", type=float, default=8.0, help="multiplica a diferença (níveis de cinza)")
    args = ap.parse_args()

    cfg = carregar_config()
    pasta_q = caminho(cfg, "quadros") / args.video
    q = pd.read_csv(pasta_q / "quadros.csv")
    q = q[(q.t_rel_s >= args.t_ini) & (q.t_rel_s <= args.t_fim)].reset_index(drop=True)
    div = pd.read_csv(caminho(cfg, "divisao"))
    conj = dict(zip(div.quadro, div.conjunto))
    q["conjunto"] = q.quadro.map(conj).fillna("fora")

    W0, H0 = cv2.imread(str(pasta_q / q.quadro[0])).shape[1::-1]
    w, h = args.largura, round(H0 * args.largura / W0)
    cinza = [cv2.cvtColor(cv2.resize(cv2.imread(str(pasta_q / n)), (w, h), interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY) for n in q.quadro]

    # alinhamento afim (ECC) ao quadro do meio do trecho
    ref = len(cinza) // 2
    g_ref = cv2.GaussianBlur(cinza[ref], (0, 0), 2).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    mats, alinh = [], []
    for g in cinza:
        M = np.eye(2, 3, dtype=np.float32)
        try:
            _, M = cv2.findTransformECC(g_ref, cv2.GaussianBlur(g, (0, 0), 2).astype(np.float32), M,
                                        cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            pass
        mats.append(M)
        alinh.append(cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE).astype(np.float32))

    treino = [a for a, c in zip(alinh, q.conjunto) if c == "treino"]
    if not treino:
        raise SystemExit("Nenhum quadro de treino no trecho: rode antes o s02 (divisão).")
    fundo = np.median(np.stack(treino), 0)

    saida = RAIZ / "dados" / "diferenca" / args.video
    saida.mkdir(parents=True, exist_ok=True)
    for n, g, a, M in zip(q.quadro, cinza, alinh, mats):
        d = a - fundo
        d -= np.median(d)  # remove mudança global de brilho
        pos = np.clip(cv2.GaussianBlur(d, (0, 0), 3) * args.ganho, 0, 255)
        ab = np.clip(np.abs(d) * args.ganho / 2, 0, 255)
        img = np.dstack([g.astype(np.float32),
                         cv2.warpAffine(pos, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),   # volta às coordenadas originais
                         cv2.warpAffine(ab, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)]).astype(np.uint8)
        cv2.imwrite(str(saida / n), img)
    json.dump({"video": args.video, "t_ini": args.t_ini, "t_fim": args.t_fim, "largura": w,
               "ganho": args.ganho, "fundo": f"mediana de {len(treino)} quadros de treino alinhados",
               "canais": {"B": "cinza", "G": "diferença positiva suavizada", "R": "|diferença|"}},
              open(saida / "parametros.json", "w"), ensure_ascii=False, indent=2)
    print(f"{len(q)} quadros -> {saida} (fundo = mediana de {len(treino)} quadros de treino)")


if __name__ == "__main__":
    main()
