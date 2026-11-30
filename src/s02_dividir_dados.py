"""Etapa 2 — Divide os dados em treino/val/teste SEM vazamento entre quadros parecidos.

Dois modos (config.yaml -> divisao.modo):
  * grupos   — cada grupo (local, data, ...) vai inteiro para um conjunto. Use com >= 3 vídeos/dias.
  * blocos   — para poucos vídeos: cada vídeo é cortado em blocos temporais CONTÍGUOS
               (ex.: 0–70% treino, 70–85% val, 85–100% teste) e os quadros a menos de
               `buffer_s` segundos de uma fronteira são descartados (são quase idênticos ao vizinho).
               Independência menor que no modo grupos: declare isso no relatório.

Uso:  python src/s02_dividir_dados.py [--fonte quadros | sr/fsrcnn_x2]
      --fonte sr/... monta um dataset paralelo com as imagens ampliadas (mesma divisão, mesmos rótulos:
      rótulos YOLO são normalizados 0–1 e valem para a imagem ampliada).
Saída: metadados/divisao.csv (por quadro) e dados/yolo[_<fonte>]/{images,labels}/<conjunto>/ + dataset.yaml
Rótulos esperados em dados/anotacoes/<video_id>/<quadro>.txt (formato YOLO; .txt vazio = quadro sem pluma).
"""
from __future__ import annotations

import argparse
import hashlib
import shutil

import numpy as np
import pandas as pd
import yaml

from comum import RAIZ, caminho, carregar_config


def dividir_grupos(grupos: list[str], proporcoes: dict, semente: int,
                   forcados_teste: list[str]) -> dict[str, str]:
    """Atribui grupos inteiros a conjuntos. Garante >= 1 grupo em treino e em val quando há >= 2 livres."""
    rng = np.random.default_rng(semente)
    livres = [g for g in sorted(grupos) if g not in forcados_teste]
    rng.shuffle(livres)
    n = len(livres)
    if n == 0:
        return {g: "teste" for g in forcados_teste}
    n_te = 0 if forcados_teste or n < 3 else max(1, round(n * proporcoes["teste"]))
    n_va = 0 if n < 2 else max(1, round(n * proporcoes["val"]))
    n_tr = n - n_va - n_te
    if n_tr < 1:
        raise ValueError(f"Só {n} grupo(s): use divisao.modo: blocos ou grave mais sequências.")
    atrib = {g: "treino" for g in livres[:n_tr]}
    atrib |= {g: "val" for g in livres[n_tr:n_tr + n_va]}
    atrib |= {g: "teste" for g in livres[n_tr + n_va:]}
    atrib |= {g: "teste" for g in forcados_teste}
    return atrib


def dividir_blocos(t_rel_s: pd.Series, proporcoes: dict, buffer_s: float) -> pd.Series:
    """Blocos contíguos no tempo (treino -> val -> teste); quadros perto das fronteiras = 'descartado'."""
    t0, t1 = t_rel_s.min(), t_rel_s.max()
    c1 = t0 + (t1 - t0) * proporcoes["treino"]
    c2 = c1 + (t1 - t0) * proporcoes["val"]
    conj = np.where(t_rel_s < c1, "treino", np.where(t_rel_s < c2, "val", "teste"))
    perto = (np.abs(t_rel_s - c1) < buffer_s) | (np.abs(t_rel_s - c2) < buffer_s)
    return pd.Series(np.where(perto, "descartado", conj), index=t_rel_s.index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonte", default="quadros", help="quadros | sr/<metodo>_x<fator>")
    args = ap.parse_args()
    cfg = carregar_config()
    d = cfg["divisao"]
    meta = pd.read_csv(caminho(cfg, "metadados_videos"), dtype=str)
    meta = meta[~meta["video_id"].str.startswith("EXEMPLO")]
    if meta.empty:
        raise SystemExit("metadados/videos.csv não tem vídeos reais (só a linha EXEMPLO).")

    # Tabela por quadro: video_id, quadro, t_rel_s, grupo, conjunto
    quadros = []
    for _, r in meta.iterrows():
        q = pd.read_csv(caminho(cfg, "quadros") / r["video_id"] / "quadros.csv")
        q["grupo"] = "|".join(str(r.get(k, "NA")) for k in d["agrupar_por"])
        quadros.append(q[["video_id", "quadro", "t_rel_s", "grupo"]])
    tab = pd.concat(quadros, ignore_index=True)
    if d.get("modo", "grupos") == "blocos":
        tab["conjunto"] = tab.groupby("video_id", group_keys=False)["t_rel_s"].apply(
            lambda s: dividir_blocos(s, d["proporcoes"], d.get("buffer_s", 5.0)))
    else:
        if tab["grupo"].nunique() < 2:
            raise SystemExit("Só 1 grupo (local|data): não há como separar treino/val/teste por grupo.\n"
                             "Use divisao.modo: blocos no config.yaml ou adicione sequências de outros dias.")
        atrib = dividir_grupos(tab["grupo"].unique().tolist(), d["proporcoes"],
                               cfg["projeto"]["semente"], d["grupos_teste_forcados"])
        tab["conjunto"] = tab["grupo"].map(atrib)
    tab.to_csv(caminho(cfg, "divisao"), index=False)

    # Ultralytics acha o rótulo trocando /images/ por /labels/: links simbólicos, sem duplicar dados.
    sufixo = "" if args.fonte == "quadros" else "_" + args.fonte.replace("/", "_")
    yolo_dir = RAIZ / "dados" / f"yolo{sufixo}"
    for sub in ("images", "labels"):  # limpa divisão anterior (senão sobram links velhos)
        shutil.rmtree(yolo_dir / sub, ignore_errors=True)
    for cache in yolo_dir.glob("labels/*.cache"):
        cache.unlink()
    anot = caminho(cfg, "anotacoes")
    contagem = {"treino": 0, "val": 0, "teste": 0}
    h = hashlib.sha256()
    for _, r in tab[tab["conjunto"] != "descartado"].iterrows():
        img = RAIZ / "dados" / args.fonte / r["video_id"] / r["quadro"]
        rot = anot / r["video_id"] / f"{img.stem}.txt"
        if not (img.exists() and rot.exists()):
            continue  # quadro não anotado (ou não ampliado): fica fora do treino/avaliação
        for sub, src in (("images", img), ("labels", rot)):
            pasta = yolo_dir / sub / r["conjunto"]
            pasta.mkdir(parents=True, exist_ok=True)
            link = pasta / src.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src.resolve())
        h.update(f"{r['conjunto']}/{r['quadro']}:{rot.read_text()}".encode())
        contagem[r["conjunto"]] += 1
    yaml.safe_dump({"path": str(yolo_dir), "train": "images/treino", "val": "images/val",
                    "test": "images/teste", "names": dict(enumerate(cfg["classes"])),
                    "versao_dados": h.hexdigest()[:12]},
                   open(yolo_dir / "dataset.yaml", "w"), allow_unicode=True)
    for nome, n in contagem.items():
        print(f"{nome}: {n} quadros anotados")
    print(f"descartados (buffer): {(tab['conjunto'] == 'descartado').sum()}")
    print(f"versão dos dados: {h.hexdigest()[:12]}  ->  {yolo_dir / 'dataset.yaml'}")
    vazios = [k for k, v in contagem.items() if v == 0]
    if vazios:
        print(f"ATENÇÃO: conjunto(s) vazio(s): {vazios}. Anote mais quadros nesses trechos/grupos.")


if __name__ == "__main__":
    main()
