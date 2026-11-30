"""Etapa 8 — Compara o deslocamento aparente da pluma com o vento ERA5 (evidência, não causalidade).

Projeta o vento ERA5 no eixo horizontal da imagem usando o azimute da câmera:
  direita-da-imagem = azimute_camera + 90°
  u_img_esperado = |V| * cos(vento_vai_para - (azimute_camera + 90°))   [>0: vento aponta p/ direita]
Compara o SINAL e a correlação com o deslocamento horizontal observado (du, px).
Câmera nadir (drone): usar rumo_tela vs. vento_vai_para com a orientação do norte na imagem.
Limitações: vento ERA5 é de grade (~28 km) e de 10 m; a pluma pode estar em outra altura;
a componente ao longo da linha de visada (profundidade) não é observável numa imagem oblíqua.

Uso:  python src/s08_comparar_vento.py --video VIDEO_ID
Saída: resultados/<video>/comparacao_vento.csv e comparacao_vento.png
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comum import RAIZ, carregar_config
from s06_analise_temporal import lacuna_max


def componente_na_imagem(vento_ms, vai_para_graus, azimute_cam_graus):
    return vento_ms * np.cos(np.radians(vai_para_graus - (azimute_cam_graus + 90.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    args = ap.parse_args()
    cfg = carregar_config()
    pasta = RAIZ / cfg["caminhos"]["resultados"] / args.video
    vid = args.video.split("_sr_")[0]
    meta = pd.read_csv(RAIZ / cfg["caminhos"]["metadados_videos"], dtype=str).set_index("video_id").loc[vid]
    if pd.isna(meta.get("azimute_camera_graus")):
        raise SystemExit("Preencha azimute_camera_graus em metadados/videos.csv (direção para onde a câmera aponta).")
    tr = pd.read_csv(pasta / "trilhas.csv")
    era = pd.read_csv(RAIZ / cfg["caminhos"]["resultados"] / vid / "era5_por_quadro.csv").drop(columns=["t_utc"])
    df = tr.merge(era, on="quadro", how="left")
    az = float(meta["azimute_camera_graus"])
    df["u_img_vento"] = componente_na_imagem(df["vento_ms"], df["vento_vai_para_graus"], az)
    d = df.dropna(subset=["du_px", "u_img_vento"])
    d = d[d["dt_s"] <= lacuna_max(tr["t_rel_s"], cfg)]
    res = {"n_pares": int(len(d))}
    if len(d) >= 3:
        res["concordancia_sinal"] = float((np.sign(d["du_px"]) == np.sign(d["u_img_vento"])).mean())
        # Correlação só faz sentido se o vento VARIA no período (ERA5 é horário: num vídeo curto é ~constante)
        if d["u_img_vento"].std() > 1e-6 and d["du_px"].std() > 1e-6:
            res["pearson_du_vs_vento_img"] = float(np.corrcoef(d["du_px"], d["u_img_vento"])[0, 1])
        else:
            res["pearson_du_vs_vento_img"] = "n/a (vento ERA5 constante no período; use vários dias/horas)"
        res["du_mediano_px"] = float(d["du_px"].median())
        res["u_img_vento_mediano_ms"] = float(d["u_img_vento"].median())
        # sensibilidade: concordância se o azimute real estiver ± incerteza
        inc = pd.to_numeric(meta.get("incerteza_azimute_graus"), errors="coerce")
        if pd.notna(inc):
            for s in (-inc, inc):
                ui = componente_na_imagem(d["vento_ms"], d["vento_vai_para_graus"], az + s)
                res[f"concordancia_sinal_az{s:+.0f}"] = float((np.sign(d["du_px"]) == np.sign(ui)).mean())
    res["incerteza_azimute_camera_graus"] = float(pd.to_numeric(meta.get("incerteza_azimute_graus"), errors="coerce"))
    pd.Series(res).to_csv(pasta / "comparacao_vento.csv", header=["valor"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(d["u_img_vento"], d["du_px"], s=8)
    ax[0].axhline(0, c="gray", lw=.5); ax[0].axvline(0, c="gray", lw=.5)
    ax[0].set(xlabel="vento ERA5 projetado no eixo x da imagem (m/s)", ylabel="du aparente (px/quadro)")
    ax[1].plot(pd.to_datetime(df["t_utc"], utc=True, format="ISO8601"), df["vento_vai_para_graus"], label="vento vai para (°)")
    ax[1].set(xlabel="UTC", ylabel="graus"); ax[1].legend()
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(pasta / "comparacao_vento.png", dpi=150)
    print(res)


if __name__ == "__main__":
    main()
