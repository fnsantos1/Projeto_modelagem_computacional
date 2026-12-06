"""Etapa 3b — Teste de super-resolução "ao contrário" e consistência das máscaras.

Sem uma versão do vídeo em resolução maior, a pergunta P5 é testada degradando os quadros:
cada quadro é reduzido por um fator e ampliado de volta por interpolação bicúbica (opcionalmente
com máscara de nitidez, que imita os detalhes artificiais de um método de super-resolução).
As versões passam pela mesma segmentação por subtração de fundo (s05b) e as máscaras são
comparadas às do original, quadro a quadro.

Também mede a consistência das máscaras do original entre quadros seguidos (P2).

Uso (depois de rodar o s05b no vídeo original):
  python src/s03b_teste_degradacao.py --video CHALEIRA_20261204 --t-ini 17 --t-fim 98
Saídas em resultados/<video>_degradacao/: comparacao_por_quadro.csv, resumo.csv, consistencia.csv
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from comum import RAIZ, caminho, carregar_config, novo_experimento, registrar

VERSOES = [("LR4", 4, False), ("LR8", 8, False), ("LR4S", 4, True)]


def degradar(im: np.ndarray, f: int, nitidez: bool) -> np.ndarray:
    H, W = im.shape[:2]
    lr = cv2.resize(im, (W // f, H // f), interpolation=cv2.INTER_AREA)
    up = cv2.resize(lr, (W, H), interpolation=cv2.INTER_CUBIC)
    if nitidez:
        up = cv2.addWeighted(up, 2.0, cv2.GaussianBlur(up, (0, 0), 3), -1.0, 0)
    return up


def mascara(pasta, quadro):
    p = pasta / "mascaras" / f"mask_{quadro}"
    return cv2.imread(str(p), 0) > 0 if p.exists() else None


def iou(a, b) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t-ini", type=float, default=0.0)
    ap.add_argument("--t-fim", type=float, default=1e9)
    args = ap.parse_args()

    cfg = carregar_config()
    pasta_q = caminho(cfg, "quadros") / args.video
    res = RAIZ / cfg["caminhos"]["resultados"]
    orig = res / f"{args.video}_fundo"
    if not (orig / "atributos.csv").exists():
        raise SystemExit("Rode antes: python src/s05b_segmentar_fundo.py --video " + args.video)
    q = pd.read_csv(pasta_q / "quadros.csv")
    exp_id, _ = novo_experimento(cfg, "degradacao", f"teste de degradação e ampliação | {args.video}")

    # 1) versões degradadas -> mesma segmentação
    for tag, f, nit in VERSOES:
        dst = caminho(cfg, "quadros") / f"{args.video}_{tag}"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy(pasta_q / "quadros.csv", dst / "quadros.csv")
        for n in q.quadro:
            cv2.imwrite(str(dst / n), degradar(cv2.imread(str(pasta_q / n)), f, nit))
        subprocess.run([sys.executable, str(RAIZ / "src" / "s05b_segmentar_fundo.py"), "--video", f"{args.video}_{tag}",
                        "--t-ini", str(args.t_ini), "--t-fim", str(args.t_fim)], check=True)

    # 2) comparação com o original
    a = pd.read_csv(orig / "atributos.csv")
    linhas, resumo = [], [{"versao": "original", "fator": 1, "nitidez": False,
                           "quadros_com_pluma": int(a.area_px.notna().sum())}]
    for tag, f, nit in VERSOES:
        pv = res / f"{args.video}_{tag}_fundo"
        r = []
        for n in a.quadro:
            mo, mv = mascara(orig, n), mascara(pv, n)
            v = iou(mo, mv) if (mo is not None and mv is not None) else np.nan
            linhas.append({"versao": tag, "quadro": n, "pluma_original": mo is not None, "pluma_versao": mv is not None, "iou": v})
            r.append(v)
        d = pd.DataFrame([l for l in linhas if l["versao"] == tag])
        resumo.append({"versao": tag, "fator": f, "nitidez": nit,
                       "quadros_com_pluma": int(d.pluma_versao.sum()),
                       "em_comum": int((d.pluma_original & d.pluma_versao).sum()),
                       "so_original": int((d.pluma_original & ~d.pluma_versao).sum()),
                       "so_versao": int((~d.pluma_original & d.pluma_versao).sum()),
                       "iou_mediano": round(float(np.nanmedian(r)), 3),
                       "iou_q1": round(float(np.nanpercentile(r, 25)), 3)})

    # 3) consistência entre quadros seguidos (original)
    cons = []
    for x, y in zip(a.quadro[:-1], a.quadro[1:]):
        m1, m2 = mascara(orig, x), mascara(orig, y)
        if m1 is not None and m2 is not None:
            cons.append({"quadro_a": x, "quadro_b": y, "iou": iou(m1, m2)})
    cons = pd.DataFrame(cons)

    saida = res / f"{args.video}_degradacao"
    saida.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(saida / "comparacao_por_quadro.csv", index=False)
    resumo = pd.DataFrame(resumo); resumo.to_csv(saida / "resumo.csv", index=False)
    cons.to_csv(saida / "consistencia.csv", index=False)
    print(resumo.to_string(index=False))
    print(f"IoU entre quadros seguidos: mediana {cons.iou.median():.2f} ({len(cons)} pares)")
    registrar(cfg, exp_id, "degradacao", f"teste de degradação e ampliação | {args.video}",
              {"resumo": resumo.to_dict("records"), "iou_consecutivo_mediano": round(float(cons.iou.median()), 3)},
              [str(saida.relative_to(RAIZ))])


if __name__ == "__main__":
    main()
