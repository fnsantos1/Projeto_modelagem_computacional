"""Etapa 4 — Treina o detector YOLO para a classe 'pluma'.

Registra: versão do ultralytics/torch, modelo base, imgsz, épocas, semente, aumentos.
Uso:  python src/s04_treinar_yolo.py [--dados dados/yolo/dataset.yaml] [--nome base]
      (para o experimento com SR, aponte --dados para um dataset.yaml com imagens ampliadas)
Saída: experimentos/<id>/yolo/ (pesos best.pt/last.pt, curvas, matriz de confusão,
       val_batch*_labels.jpg vs val_batch*_pred.jpg para inspeção visual)
"""
from __future__ import annotations

import argparse
import json
import platform

import yaml

from comum import RAIZ, carregar_config, fixar_semente, novo_experimento, registrar, sha256_arquivo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dados", default="dados/yolo/dataset.yaml")
    ap.add_argument("--nome", default="base")
    args = ap.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO

    cfg = carregar_config()
    y = cfg["yolo"]
    semente = cfg["projeto"]["semente"]
    fixar_semente(semente)
    exp_id, pasta = novo_experimento(cfg, f"yolo_{args.nome}", f"Treino YOLO com {args.dados}")
    ambiente = {"python": platform.python_version(), "ultralytics": ultralytics.__version__,
                "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    (pasta / "ambiente.json").write_text(json.dumps(ambiente, indent=2))

    modelo = YOLO(y["modelo_base"])
    modelo.train(data=str(RAIZ / args.dados), imgsz=y["imgsz"], epochs=y["epocas"],
                 batch=y["batch"], patience=y["paciencia"], seed=semente, deterministic=True,
                 project=str(pasta), name="yolo", exist_ok=True, **y["aumentos"])

    # Avaliação final no conjunto de TESTE independente (nunca usado para ajustar nada)
    best = pasta / "yolo" / "weights" / "best.pt"
    m = YOLO(best).val(data=str(RAIZ / args.dados), split="test", imgsz=y["imgsz"],
                       project=str(pasta), name="teste", exist_ok=True)
    metricas = {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
                "precisao": float(m.box.mp), "revocacao": float(m.box.mr)}
    (pasta / "metricas_teste.json").write_text(json.dumps(metricas, indent=2))
    registrar(cfg, exp_id, "yolo", f"{args.nome} | {args.dados}", metricas | ambiente,
              [str(best.relative_to(RAIZ)), f"sha256:{sha256_arquivo(best)[:16]}"],
              versao_dados=str(yaml.safe_load(open(RAIZ / args.dados)).get("versao_dados", "")))
    print(json.dumps(metricas, indent=2))


if __name__ == "__main__":
    main()
