"""Etapa 1 — Extrai quadros com carimbo de tempo UTC e hash de procedência.

Aceita dois tipos de fonte (coluna `tipo_fonte` em metadados/videos.csv):
  * video   — arquivo de vídeo em dados/brutos/. t_utc = hora_inicio_utc + tempo do quadro.
  * imagens — PASTA em dados/brutos/ com imagens de webcam/timelapse (vulcão, chaminé, etc.).
              O horário de cada imagem vem do nome do arquivo, pelo padrão `padrao_tempo_arquivo`
              (ex.: %Y%m%d_%H%M%S para "cam_20261124_101500.jpg"), no fuso `fuso_iana`.
              Sem padrão, usa hora_inicio + i * intervalo_s.
Se hora_inicio_utc estiver vazio, é calculado de data_local + hora_inicio_local + fuso_iana
e gravado de volta no CSV. Os originais nunca são alterados.

Uso:  python src/s01_extrair_quadros.py [--video VIDEO_ID]
Saída: dados/quadros/<video_id>/*.png e dados/quadros/<video_id>/quadros.csv
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import pandas as pd

from comum import caminho, carregar_config, sha256_arquivo

UTC = ZoneInfo("UTC")
EXT_IMG = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def vazio(x) -> bool:
    return x is None or (isinstance(x, float) and x != x) or str(x).strip() == ""


def inicio_utc(linha: pd.Series) -> datetime | None:
    if not vazio(linha.get("hora_inicio_utc")):
        t = datetime.fromisoformat(str(linha["hora_inicio_utc"]).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=UTC)
    if vazio(linha.get("data_local")) or vazio(linha.get("hora_inicio_local")):
        return None
    local = datetime.fromisoformat(f"{linha['data_local']}T{linha['hora_inicio_local']}")
    return local.replace(tzinfo=ZoneInfo(linha["fuso_iana"])).astimezone(UTC)


def tempo_do_nome(nome: str, padrao: str, fuso: str) -> datetime | None:
    """Converte um padrão strftime em regex e extrai a data/hora do nome do arquivo."""
    tokens = {"%Y": r"\d{4}", "%m": r"\d{2}", "%d": r"\d{2}", "%H": r"\d{2}",
              "%M": r"\d{2}", "%S": r"\d{2}", "%j": r"\d{3}", "%y": r"\d{2}"}
    rx = re.escape(padrao)
    for k, v in tokens.items():
        rx = rx.replace(re.escape(k), v)
    m = re.search(rx, nome)
    if not m:
        return None
    return datetime.strptime(m.group(0), padrao).replace(tzinfo=ZoneInfo(fuso)).astimezone(UTC)


def reduzir(img, cfg: dict):
    """Reduz para extracao.lado_maior_px (ex.: vídeo 4K -> 1920). Retorna (img, escala)."""
    lim = cfg["extracao"].get("lado_maior_px")
    h, w = img.shape[:2]
    if not lim or max(h, w) <= lim:
        return img, 1.0
    e = lim / max(h, w)
    return cv2.resize(img, (round(w * e), round(h * e)), interpolation=cv2.INTER_AREA), e


def _registro(linha, nome, i, t, t0, img, hash_fonte, escala=1.0) -> dict:
    h, w = img.shape[:2]
    # formato FIXO (sempre com milissegundos): misturar "...:00+00:00" e "...:00.500+00:00" quebra o pandas
    return {"video_id": linha["video_id"], "quadro": nome, "indice": i,
            "t_utc": t.astimezone(UTC).isoformat(timespec="milliseconds"),
            "t_rel_s": (t - t0).total_seconds(), "largura": w, "altura": h,
            "escala_vs_original": round(escala, 6), "sha256_fonte": hash_fonte}


def extrair_video(cfg: dict, linha: pd.Series, destino: Path) -> list[dict]:
    origem = caminho(cfg, "videos_brutos") / linha["arquivo"]
    cap = cv2.VideoCapture(str(origem))
    if not cap.isOpened():
        raise FileNotFoundError(origem)
    t0 = inicio_utc(linha)
    if t0 is None:
        raise ValueError(f"{linha['video_id']}: informe hora_inicio_utc ou data/hora local + fuso")
    fps = cap.get(cv2.CAP_PROP_FPS) or float(linha["fps"])
    passo = max(1, round(fps / cfg["extracao"]["fps_amostragem"]))
    hash_fonte, regs, i = sha256_arquivo(origem), [], 0
    while True:
        ok, quadro = cap.read()
        if not ok:
            break
        if i % passo == 0:
            # índice/fps é determinístico; POS_MSEC varia entre backends (aponta p/ quadro seguinte em alguns)
            t = t0 + timedelta(seconds=i / fps)
            nome = f"{linha['video_id']}_{i:06d}.{cfg['extracao']['formato']}"
            quadro, esc = reduzir(quadro, cfg)
            cv2.imwrite(str(destino / nome), quadro)
            regs.append(_registro(linha, nome, i, t, t0, quadro, hash_fonte, esc))
        i += 1
    cap.release()
    return regs


def extrair_imagens(cfg: dict, linha: pd.Series, destino: Path) -> list[dict]:
    pasta = caminho(cfg, "videos_brutos") / linha["arquivo"]
    arquivos = sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXT_IMG)
    if not arquivos:
        raise FileNotFoundError(f"nenhuma imagem em {pasta}")
    padrao, fuso = linha.get("padrao_tempo_arquivo"), linha.get("fuso_iana") or "UTC"
    t_ini = inicio_utc(linha)
    tempos = []
    for i, p in enumerate(arquivos):
        t = None if vazio(padrao) else tempo_do_nome(p.name, padrao, fuso)
        if t is None:
            if t_ini is None or vazio(linha.get("intervalo_s")):
                raise ValueError(f"{p.name}: sem horário (defina padrao_tempo_arquivo ou hora_inicio + intervalo_s)")
            t = t_ini + timedelta(seconds=i * float(linha["intervalo_s"]))
        tempos.append(t)
    ordem = sorted(range(len(arquivos)), key=lambda k: tempos[k])
    t0, regs = tempos[ordem[0]], []
    for i, k in enumerate(ordem):
        img = cv2.imread(str(arquivos[k]))
        if img is None:
            print(f"  aviso: não consegui ler {arquivos[k].name}; ignorado")
            continue
        nome = f"{linha['video_id']}_{i:06d}.{cfg['extracao']['formato']}"
        img, esc = reduzir(img, cfg)
        cv2.imwrite(str(destino / nome), img)
        r = _registro(linha, nome, i, tempos[k], t0, img, sha256_arquivo(arquivos[k]), esc)
        regs.append(r | {"arquivo_original": arquivos[k].name})
    return regs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="processa só este video_id")
    args = ap.parse_args()
    cfg = carregar_config()
    meta_path = caminho(cfg, "metadados_videos")
    meta = pd.read_csv(meta_path, dtype=str)
    for idx, linha in meta.iterrows():
        if (args.video and linha["video_id"] != args.video) or linha["video_id"].startswith("EXEMPLO"):
            continue
        destino = caminho(cfg, "quadros") / linha["video_id"]
        destino.mkdir(parents=True, exist_ok=True)
        tipo = "video" if vazio(linha.get("tipo_fonte")) else linha["tipo_fonte"].strip()
        regs = (extrair_imagens if tipo == "imagens" else extrair_video)(cfg, linha, destino)
        df = pd.DataFrame(regs)
        df.to_csv(destino / "quadros.csv", index=False)
        if vazio(linha.get("hora_inicio_utc")):
            meta.loc[idx, "hora_inicio_utc"] = df["t_utc"].iloc[0]
        dt = pd.to_datetime(df["t_utc"]).diff().dt.total_seconds()
        print(f"{linha['video_id']}: {len(df)} quadros | {df['t_utc'].iloc[0]} → {df['t_utc'].iloc[-1]} UTC"
              f" | intervalo mediano {dt.median():.2f}s, máx {dt.max():.2f}s")
    meta.to_csv(meta_path, index=False)


if __name__ == "__main__":
    main()
