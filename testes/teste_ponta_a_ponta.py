"""Teste de ponta a ponta do pipeline com uma webcam SINTÉTICA (não usa nem altera seus dados reais).

Gera 3 "dias" de imagens de webcam: uma chaminé com pluma de vapor (sem fogo) que deriva com o vento,
nuvens como distratores, alguns quadros sem pluma, rótulos YOLO e máscaras "revisadas" exatas,
e um arquivo ERA5 falso com vento conhecido (dias 1 e 2 para LESTE, dia 3 para OESTE).

Uso (na raiz do repositório):
  python testes/teste_ponta_a_ponta.py            # rápido (~20 s): sem YOLO/SAM
  python testes/teste_ponta_a_ponta.py --completo # treina YOLO e roda SAM2 (~10–15 min em CPU; baixa ~170 MB de pesos)

O modo rápido substitui YOLO+SAM por uma segmentação por limiar de brilho e VERIFICA que:
  * os horários dos quadros saem em UTC e na ordem certa;
  * a divisão por grupos coloca cada dia inteiro em um único conjunto;
  * a comparação com o vento recupera o sentido nos dois casos (leste e oeste);
  * a avaliação da segmentação compara a máscara AUTOMÁTICA com a revisada (sem vazamento).
O modo completo verifica que todas as etapas rodam e geram as saídas esperadas.
Os resultados ficam em testes/saida/ (ignorada pelo Git).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import xarray as xr
import yaml

RAIZ = Path(__file__).resolve().parents[1]
W, H, N = 320, 192, 60
DIAS = [("20261120", +1), ("20261121", +1), ("20261122", -1)]  # +1 = vento/pluma para leste


def gerar(proj: Path) -> None:
    rng = np.random.default_rng(0)
    linhas = []
    for data, sentido in DIAS:
        vid = f"CAM_{data}"
        bruto = proj / "dados/brutos" / vid
        anot = proj / "dados/anotacoes" / vid
        (anot / "mascaras_revisadas").mkdir(parents=True)
        bruto.mkdir(parents=True)
        t0 = datetime.strptime(data + "120000", "%Y%m%d%H%M%S")
        for i in range(N):
            t = t0 + timedelta(seconds=30 * i)
            img = np.zeros((H, W, 3), np.float32)
            img[:] = np.linspace(200, 140, H)[:, None, None] * np.array([1.0, 0.85, 0.6])  # céu
            for c in range(2):  # nuvens = negativos difíceis
                cv2.ellipse(img, (int((40 + 150 * c + 2 * i) % W), 30 + 20 * c), (35, 10), 0, 0, 360, (235, 235, 235), -1)
            img = cv2.GaussianBlur(img, (0, 0), 3)
            cv2.rectangle(img, (150, 150), (160, H), (60, 60, 60), -1)  # chaminé
            mask = np.zeros((H, W), np.uint8)
            tem = i % 15 != 7  # alguns quadros sem pluma
            if tem:
                x0 = 155 + sentido * 1.5 * i
                pts = np.array([[155, 150], [x0 + sentido * 40, 110], [x0 + sentido * 80, 95],
                                [x0 + sentido * 85, 120], [160, 155]], np.int32)
                cv2.fillPoly(mask, [pts], 1)
                m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)[..., None]
                img = img * (1 - 0.7 * m) + 225 * 0.7 * m
            img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(bruto / f"cam_{t:%Y%m%d_%H%M%S}.jpg"), img)
            stem = f"{vid}_{i:06d}"
            if tem:
                ys, xs = np.nonzero(mask)
                x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
                (anot / f"{stem}.txt").write_text(
                    f"0 {(x1 + x2) / 2 / W:.5f} {(y1 + y2) / 2 / H:.5f} {(x2 - x1) / W:.5f} {(y2 - y1) / H:.5f}\n")
                if i % 10 == 0:
                    cv2.imwrite(str(anot / "mascaras_revisadas" / f"{stem}.png"), mask * 255)
            else:
                (anot / f"{stem}.txt").write_text("")  # quadro negativo
        linhas.append(dict(video_id=vid, tipo_fonte="imagens", arquivo=vid, fonte="sintetico", data_local=data,
                           fuso_iana="UTC", padrao_tempo_arquivo="%Y%m%d_%H%M%S", lat_camera="37.75",
                           lon_camera="15.0", azimute_camera_graus="0", incerteza_azimute_graus="10",
                           local="sintetico", tipo_pluma="vapor"))
    pd.DataFrame(linhas).to_csv(proj / "metadados/videos.csv", index=False)

    tt = pd.date_range("2026-11-20", "2026-11-23", freq="h")
    u = np.where(tt < pd.Timestamp("2026-11-22"), 5.0, -5.0)
    lat, lon = np.arange(38.25, 37.24, -0.25), np.arange(14.5, 15.51, 0.25)
    forma = (len(tt), len(lat), len(lon))
    dims = ("valid_time", "latitude", "longitude")
    ds = xr.Dataset({"u10": (dims, np.broadcast_to(u[:, None, None], forma).copy()),
                     "v10": (dims, np.zeros(forma)), "t2m": (dims, np.full(forma, 288.15))},
                    coords={"valid_time": tt, "latitude": lat, "longitude": lon})
    (proj / "dados/era5").mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(proj / "dados/era5/era5.nc")


def segmentacao_simples(proj: Path, vid: str) -> None:
    """Substituto de YOLO+SAM no modo rápido: mesmas colunas e arquivos que o s05 grava."""
    sys.path.insert(0, str(proj / "src"))
    from atributos import atributos_mascara, limpar_mascara
    q = pd.read_csv(proj / "dados/quadros" / vid / "quadros.csv")
    out = proj / "resultados" / vid / "mascaras"
    out.mkdir(parents=True, exist_ok=True)
    rev = proj / "dados/anotacoes" / vid / "mascaras_revisadas"
    linhas = []
    for _, r in q.iterrows():
        img = cv2.imread(str(proj / "dados/quadros" / vid / r.quadro), 0)
        m = (img > 185).astype(np.uint8)
        m[:60] = 0  # ignora a faixa das nuvens
        m = limpar_mascara(m)
        base = dict(quadro=r.quadro, t_utc=r.t_utc, t_rel_s=r.t_rel_s, img_largura=img.shape[1],
                    img_altura=img.shape[0], conf_yolo=np.nan)
        auto = m if m.sum() > 150 else None
        if auto is not None:
            cv2.imwrite(str(out / f"mask_auto_{r.quadro}"), auto * 255)
        if (rev / r.quadro).exists():
            final, origem = (cv2.imread(str(rev / r.quadro), 0) > 0).astype(np.uint8), "revisada"
        else:
            final, origem = auto, ("limiar" if auto is not None else "ausente")
        a = atributos_mascara(final) if final is not None else None
        if a is None:
            linhas.append(base | dict(detectado=False, origem_mascara="ausente"))
            continue
        cv2.imwrite(str(out / f"mask_{r.quadro}"), final * 255)
        linhas.append(base | dict(detectado=True, origem_mascara=origem) | a)
    pd.DataFrame(linhas).to_csv(proj / "resultados" / vid / "atributos.csv", index=False)


def rodar(proj: Path, *args: str) -> str:
    print(f"$ python {' '.join(args)}")
    r = subprocess.run([sys.executable, *args], cwd=proj, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FALHOU: {' '.join(args)}")
    linhas = [l for l in r.stdout.strip().splitlines() if l.strip()]
    for l in linhas[-3:]:
        print("   ", l[:160])
    return r.stdout


def checar(cond: bool, msg: str, falhas: list) -> None:
    print(("  OK    " if cond else "  FALHA ") + msg)
    if not cond:
        falhas.append(msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--completo", action="store_true", help="treina YOLO e roda SAM2 de verdade")
    args = ap.parse_args()

    proj = RAIZ / "testes" / "saida" / "projeto"
    shutil.rmtree(proj, ignore_errors=True)
    proj.mkdir(parents=True)
    shutil.copytree(RAIZ / "src", proj / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(RAIZ / "config.yaml", proj / "config.yaml")
    for d in ("metadados", "experimentos", "resultados"):
        (proj / d).mkdir()
    cfg = yaml.safe_load(open(proj / "config.yaml"))
    cfg["yolo"].update(epocas=15, imgsz=320, batch=8, conf_inferencia=0.1)
    cfg["super_resolucao"]["metodo"] = "bicubico"
    cfg["divisao"]["modo"] = "grupos"
    yaml.safe_dump(cfg, open(proj / "config.yaml", "w"), allow_unicode=True, sort_keys=False)

    print(f"Projeto de teste em {proj}\n\n[1] gerando webcam sintética e ERA5 falso")
    gerar(proj)
    print("\n[2] etapas do pipeline")
    rodar(proj, "src/s01_extrair_quadros.py")
    rodar(proj, "src/s02_dividir_dados.py")
    rodar(proj, "src/s03_super_resolucao.py", "--video", "CAM_20261120")

    vids = [f"CAM_{d}" for d, _ in DIAS]
    if args.completo:
        rodar(proj, "src/s04_treinar_yolo.py")
        pesos = sorted((proj / "experimentos").glob("*_yolo_base/yolo/weights/best.pt"))[-1].relative_to(proj)
        for v in vids:
            rodar(proj, "src/s05_segmentar.py", "--video", v, "--pesos", str(pesos))
        rodar(proj, "src/s09_avaliar.py", "deteccao", "--pesos", str(pesos))
    else:
        print("$ (modo rápido) segmentação por limiar no lugar de YOLO+SAM")
        for v in vids:
            segmentacao_simples(proj, v)

    concord = {}
    for v in vids:
        rodar(proj, "src/s06_analise_temporal.py", "--video", v)
        rodar(proj, "src/s07_era5.py", "associar", "--video", v)
        rodar(proj, "src/s08_comparar_vento.py", "--video", v)
        rodar(proj, "src/s09_avaliar.py", "segmentacao", "--video", v)
        c = pd.read_csv(proj / "resultados" / v / "comparacao_vento.csv", index_col=0)["valor"]
        concord[v] = float(c["concordancia_sinal"])

    print("\n[3] verificações")
    falhas: list[str] = []
    q = pd.read_csv(proj / "dados/quadros/CAM_20261120/quadros.csv")
    checar(q["t_utc"].iloc[0] == "2026-11-20T12:00:00.000+00:00", "primeiro horário em UTC lido do nome do arquivo", falhas)
    checar(bool((q["t_rel_s"].diff().dropna() == 30).all()), "quadros ordenados, 30 s entre eles", falhas)
    div = pd.read_csv(proj / "metadados/divisao.csv")
    checar(bool((div.groupby("video_id")["conjunto"].nunique() == 1).all()), "cada dia inteiro em um só conjunto", falhas)
    checar(set(div["conjunto"]) == {"treino", "val", "teste"}, "treino, validação e teste não vazios", falhas)
    era = pd.read_csv(proj / "resultados/CAM_20261122/era5_por_quadro.csv")
    checar(bool(np.allclose(era["vento_vai_para_graus"], 270)), "ERA5: dia 3 com vento indo para oeste (270°)", falhas)
    for p in ("atributos.csv", "trilhas.csv", "comparacao_vento.png", "avaliacao_segmentacao.csv"):
        checar((proj / "resultados/CAM_20261120" / p).exists(), f"saída gerada: {p}", falhas)
    aval = pd.read_csv(proj / "resultados/CAM_20261120/avaliacao_segmentacao.csv")
    checar(aval["iou"].mean() < 0.999, f"avaliação compara automática × revisada (IoU médio {aval['iou'].mean():.2f}, não 1,00)", falhas)
    if not args.completo:  # com o limiar a máscara é boa: a direção do vento tem de ser recuperada
        checar(concord["CAM_20261120"] > 0.8, f"vento para leste: concordância {concord['CAM_20261120']:.0%}", falhas)
        checar(concord["CAM_20261122"] > 0.8, f"vento para oeste: concordância {concord['CAM_20261122']:.0%}", falhas)
    else:
        print(f"  info  concordância com o vento: {', '.join(f'{k}={v:.0%}' for k, v in concord.items())}"
              " (depende da qualidade do YOLO de 15 épocas)")

    print(f"\n{'TUDO CERTO' if not falhas else f'{len(falhas)} FALHA(S)'} — saídas em {proj / 'resultados'}")
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
