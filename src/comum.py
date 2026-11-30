"""Utilitários compartilhados: configuração, registro de experimentos, hashes."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parents[1]


def carregar_config(caminho: str | Path = RAIZ / "config.yaml") -> dict:
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f)


def caminho(cfg: dict, chave: str) -> Path:
    return RAIZ / cfg["caminhos"][chave]


def fixar_semente(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    try:
        import torch
        torch.manual_seed(semente)
        torch.cuda.manual_seed_all(semente)
    except ImportError:
        pass


def sha256_arquivo(p: Path, bloco: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(bloco):
            h.update(chunk)
    return h.hexdigest()


def hash_config(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def commit_git() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "sem-git"


def novo_experimento(cfg: dict, etapa: str, descricao: str) -> tuple[str, Path]:
    """Cria experimentos/<id>/ com cópia da config e devolve (id, pasta)."""
    agora = datetime.now(timezone.utc)
    exp_id = f"{agora:%Y%m%dT%H%M%SZ}_{etapa}"
    pasta = caminho(cfg, "experimentos") / exp_id
    pasta.mkdir(parents=True, exist_ok=True)
    shutil.copy(RAIZ / "config.yaml", pasta / "config.yaml")
    (pasta / "descricao.txt").write_text(descricao, encoding="utf-8")
    return exp_id, pasta


def registrar(cfg: dict, exp_id: str, etapa: str, descricao: str, metricas: dict,
              artefatos: list[str] | None = None, decisoes: str = "",
              versao_dados: str = "") -> None:
    """Acrescenta uma linha em experimentos/registro.csv."""
    reg = caminho(cfg, "experimentos") / "registro.csv"
    novo = not reg.exists()
    with open(reg, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if novo:
            w.writerow(["exp_id", "data_utc", "etapa", "git_commit", "versao_dados",
                        "config_hash", "descricao", "metricas", "artefatos", "decisoes"])
        w.writerow([exp_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), etapa,
                    commit_git(), versao_dados, hash_config(cfg), descricao,
                    json.dumps(metricas, ensure_ascii=False), ";".join(artefatos or []), decisoes])
