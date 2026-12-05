"""Etapa 5b — Segmentação da pluma por SUBTRAÇÃO DE FUNDO (alternativa ao YOLO+SAM para câmera fixa).

Para câmera fixa e pluma fraca (vapor de baixo contraste, sem borda nítida), o SAM tende a devolver
"bolhas" e depende do detector. Aqui a máscara é física: pixels mais claros que o fundo mediano.

Passos:
  1. Lê os quadros de dados/quadros/<video>/ entre --t-ini e --t-fim (s), reduzidos para --largura px.
  2. Alinha cada quadro a uma referência (t mais próximo de --t-ref) com transformação afim (ECC):
     a câmera de celular deriva alguns pixels (estabilização), o que estragaria o fundo mediano.
  3. Fundo = mediana dos quadros alinhados. d = gaussiana(cinza - fundo, sigma) e subtrai a mediana de d
     na área útil (corrige variações globais de brilho).
  4. Área útil = --roi (fração da imagem: x0,y0,x1,y1) ∩ pixels de baixa variabilidade temporal
     (exclui folhas ao vento, bordas da coluna e da tampa, que "piscam" com a deriva residual).
  5. Máscara = d > --limiar (níveis de cinza), abertura+fechamento, componentes com área >= --area-min.
  6. A máscara volta às coordenadas do quadro ORIGINAL pela afim inversa e é redimensionada.
Saída: resultados/<video>_fundo/atributos.csv (mesmas colunas do s05; origem_mascara=subtracao_fundo),
       mascaras/mask_*.png, folha_overlays.jpg e parametros.json. Depois rode:
       python src/s06_analise_temporal.py --video <video>_fundo

Uso:  python src/s05b_segmentar_fundo.py --video CHALEIRA_20261204 --t-ini 17 --t-fim 98
Limitações (declarar no relatório): vapor sobre regiões excluídas (folhas, tampa) não é segmentado;
o limiar foi escolhido na revisão visual do treino (3 níveis de cinza no vídeo da chaleira).
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from atributos import atributos_mascara
from comum import RAIZ, caminho, carregar_config


def alinhar(quadros: list[np.ndarray], ref: int) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """ECC afim em meia escala. Retorna quadros alinhados, matrizes A (alinhado -> original) e correlação."""
    cinza = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5).astype(np.float32) / 255
    r = cinza(quadros[ref]); h, w = quadros[0].shape[:2]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    alinhados, mats, ccs = [], [], []
    for im in quadros:
        A = np.eye(2, 3, dtype=np.float32)
        try:
            cc, A = cv2.findTransformECC(r, cinza(im), A, cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            cc = -1.0
        A[:, 2] *= 2  # meia escala -> escala de trabalho
        alinhados.append(cv2.warpAffine(im, A, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE))
        mats.append(A); ccs.append(float(cc))
    return alinhados, mats, ccs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t-ini", type=float, default=0.0, help="início do trecho com câmera estável (s)")
    ap.add_argument("--t-fim", type=float, default=1e9)
    ap.add_argument("--t-ref", type=float, default=None, help="quadro de referência do alinhamento (padrão: meio)")
    ap.add_argument("--roi", default="0.3125,0.074,0.719,0.8", help="área útil x0,y0,x1,y1 (fração da imagem)")
    ap.add_argument("--limiar", type=float, default=3.0, help="níveis de cinza acima do fundo")
    ap.add_argument("--sigma", type=float, default=6.0)
    ap.add_argument("--area-min", type=int, default=500, help="px, na largura de trabalho")
    ap.add_argument("--largura", type=int, default=960, help="largura de trabalho (px)")
    args = ap.parse_args()

    cfg = carregar_config()
    pasta_q = caminho(cfg, "quadros") / args.video
    q = pd.read_csv(pasta_q / "quadros.csv")
    q = q[(q.t_rel_s >= args.t_ini) & (q.t_rel_s <= args.t_fim)].reset_index(drop=True)
    if q.empty:
        raise SystemExit("Nenhum quadro no intervalo pedido.")
    orig = cv2.imread(str(pasta_q / q.quadro[0])); H0, W0 = orig.shape[:2]
    esc = args.largura / W0; w, h = args.largura, round(H0 * esc)
    quadros = [cv2.resize(cv2.imread(str(pasta_q / n)), (w, h), interpolation=cv2.INTER_AREA) for n in q.quadro]
    t_ref = args.t_ref if args.t_ref is not None else (q.t_rel_s.min() + q.t_rel_s.max()) / 2
    ref = int((q.t_rel_s - t_ref).abs().idxmin())
    al, mats, ccs = alinhar(quadros, ref)
    print(f"{len(q)} quadros alinhados ao de t={q.t_rel_s[ref]:.1f}s | correlação ECC mín {min(ccs):.3f}")

    al = np.stack(al).astype(np.float32)
    fundo = np.median(al, 0)
    g_fundo = cv2.cvtColor(fundo.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    D = np.stack([cv2.GaussianBlur(cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) - g_fundo,
                                   (0, 0), args.sigma) for a in al])
    x0, y0, x1, y1 = (float(v) for v in args.roi.split(","))
    util = np.zeros((h, w), bool); util[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)] = True
    sd = D.std(0)
    util &= sd < np.percentile(sd[util], 60) * 1.6
    util = cv2.erode(util.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

    saida = RAIZ / cfg["caminhos"]["resultados"] / f"{args.video}_fundo"
    (saida / "mascaras").mkdir(parents=True, exist_ok=True)
    k_open, k_close = np.ones((5, 5), np.uint8), np.ones((9, 9), np.uint8)
    linhas, tiles = [], []
    for k, lin in q.iterrows():
        d = D[k] - np.median(D[k][util])
        b = ((d > args.limiar) & util).astype(np.uint8)
        b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)
        n, rot, st, _ = cv2.connectedComponentsWithStats(b)
        b = np.isin(rot, [j for j in range(1, n) if st[j, cv2.CC_STAT_AREA] >= args.area_min]).astype(np.uint8)
        m_orig = cv2.warpAffine(b, mats[k], (w, h), flags=cv2.INTER_NEAREST)       # alinhado -> quadro original
        m_orig = cv2.resize(m_orig, (W0, H0), interpolation=cv2.INTER_NEAREST)
        base = {"quadro": lin.quadro, "t_utc": lin.t_utc, "t_rel_s": lin.t_rel_s,
                "img_largura": W0, "img_altura": H0, "conf_yolo": np.nan, "ecc": ccs[k]}
        att = atributos_mascara(m_orig)
        if att is None:
            linhas.append(base | {"detectado": False, "origem_mascara": "subtracao_fundo"})
            continue
        cv2.imwrite(str(saida / "mascaras" / f"mask_{lin.quadro}"), m_orig * 255)
        linhas.append(base | {"detectado": True, "origem_mascara": "subtracao_fundo"} | att)
        if len(tiles) < 12 and k % max(1, len(q) // 12) == 0:
            fw = cv2.warpAffine(fundo, mats[k], (w, h), borderMode=cv2.BORDER_REPLICATE)
            ov = np.clip(quadros[k] + 5 * (quadros[k].astype(np.float32) - fw), 0, 255).astype(np.uint8)
            mm = cv2.resize(m_orig, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            ov[mm] = (0.5 * ov[mm] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
            cv2.putText(ov, f"t={lin.t_rel_s:.1f}s", (10, 30), 0, 1, (255, 255, 255), 2)
            tiles.append(cv2.resize(ov, (480, round(480 * h / w))))
    df = pd.DataFrame(linhas)
    df.to_csv(saida / "atributos.csv", index=False)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(saida / "folha_overlays.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    (saida / "parametros.json").write_text(json.dumps(vars(args) | {"t_ref_usado": float(q.t_rel_s[ref])}, indent=2))
    print(f"{len(df)} quadros; {int(df.detectado.sum())} com pluma -> {saida / 'atributos.csv'}")


if __name__ == "__main__":
    main()
