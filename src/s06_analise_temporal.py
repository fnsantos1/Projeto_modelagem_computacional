"""Etapa 6 — Associação temporal e deslocamento aparente (em pixels).

Associa detecções consecutivas por IoU de caixas e/ou distância entre centroides.
Lacunas > lacuna_max_intervalos x intervalo mediano encerram a trilha (NÃO se interpola trajetória sem observação).
Deslocamento aparente: d_t = c_t - c_{t-1} = (du, dv), em px e px/s (NÃO é velocidade física).
Sentido de deslocamento: azimute na imagem (0°=direita, 90°=baixo) e rumo "tela" (0°=cima, horário).

Uso:  python src/s06_analise_temporal.py --video VIDEO_ID
Saída: resultados/<video>/trilhas.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from comum import RAIZ, carregar_config


def iou_caixas(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1)
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter
    return inter / ua if ua else 0.0


def lacuna_max(t_rel_s: pd.Series, cfg: dict) -> float:
    """Lacuna máxima (s) = N x intervalo mediano de amostragem (funciona p/ vídeo e webcam)."""
    passo = float(np.median(np.diff(np.sort(t_rel_s.dropna().unique())))) if t_rel_s.nunique() > 1 else 1.0
    return cfg["rastreamento"]["lacuna_max_intervalos"] * passo


def construir_trilhas(df: pd.DataFrame, cfg: dict, diag: float) -> pd.DataFrame:
    r = cfg["rastreamento"]
    df = df.sort_values("t_rel_s").reset_index(drop=True).copy()
    lim = lacuna_max(df["t_rel_s"], cfg)
    df["trilha"] = -1
    prox, ult = 0, None  # ult: índice da última detecção da trilha corrente
    for i, lin in df.iterrows():
        if not lin["detectado"]:
            continue
        if ult is not None:
            ant = df.loc[ult]
            dt = lin["t_rel_s"] - ant["t_rel_s"]
            bb = lambda x: tuple(float(v) for v in (x["bbox_x0"], x["bbox_y0"], x["bbox_x1"], x["bbox_y1"]))
            dist = np.hypot(lin["cx"] - ant["cx"], lin["cy"] - ant["cy"]) / diag
            mesma = dt <= lim and (iou_caixas(bb(lin), bb(ant)) >= r["iou_min"]
                                                  or dist <= r["dist_max_frac"])
            if not mesma:
                prox += 1
        df.loc[i, "trilha"] = prox
        ult = i
    return df


def adicionar_deslocamento(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("du_px", "dv_px", "dt_s", "vel_aparente_px_s", "azimute_img_graus", "rumo_tela_graus"):
        df[col] = np.nan
    for _, g in df[df["trilha"] >= 0].groupby("trilha"):
        g = g.sort_values("t_rel_s")
        du, dv, dt = g["cx"].diff(), g["cy"].diff(), g["t_rel_s"].diff()
        df.loc[g.index, "du_px"], df.loc[g.index, "dv_px"], df.loc[g.index, "dt_s"] = du, dv, dt
        df.loc[g.index, "vel_aparente_px_s"] = np.hypot(du, dv) / dt
        df.loc[g.index, "azimute_img_graus"] = np.degrees(np.arctan2(dv, du)) % 360
        # rumo de "tela": 0=topo, 90=direita (dv negativo = sobe na imagem)
        df.loc[g.index, "rumo_tela_graus"] = np.degrees(np.arctan2(du, -dv)) % 360
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="nome da pasta em resultados/ (ex.: V ou V_sr_fsrcnn_x2)")
    args = ap.parse_args()
    cfg = carregar_config()
    pasta = RAIZ / cfg["caminhos"]["resultados"] / args.video
    df = pd.read_csv(pasta / "atributos.csv")
    if not df["detectado"].any():
        raise SystemExit("Nenhum quadro com pluma detectada: nada para rastrear.")
    b = df["bbox"].astype(str).str.strip("() ").str.split(",", expand=True)
    df[["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]] = b.apply(pd.to_numeric, errors="coerce")
    # diagonal da imagem efetivamente analisada (original ou ampliada)
    diag = float(np.hypot(df["img_largura"].iloc[0], df["img_altura"].iloc[0]))
    out = adicionar_deslocamento(construir_trilhas(df, cfg, diag))
    out.to_csv(pasta / "trilhas.csv", index=False)
    n_lac = int((~df["detectado"]).sum())
    print(f"{out['trilha'].max() + 1} trilhas; {n_lac} quadros sem detecção (lacunas)")


if __name__ == "__main__":
    main()
