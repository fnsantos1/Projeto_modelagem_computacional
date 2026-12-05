"""Etapa 10 — Base pública IJmond (câmeras fixas, Tata Steel, Holanda): inclinação da pluma x vento ERA5.

As imagens da IJmond são QUADROS ISOLADOS (minutos a dias de distância), não um vídeo contínuo:
o deslocamento entre quadros (s06/s08) não faz sentido. O indicador do vento em cada quadro é a
INCLINAÇÃO da pluma: para que lado o eixo principal da fumaça tomba ao subir.

Passos:
  1. inclinacao: lê as máscaras anotadas à mão (valor 255 = fumaça densa, 155 = rala), separa os
     componentes conexos e calcula, para cada um, o eixo principal (PCA) apontando para CIMA.
     lean = componente horizontal desse eixo (-1..1; + = topo tomba para a DIREITA da imagem),
     média ponderada pela área. Só entram componentes alongados (excentricidade >= --exc-min).
  2. era5: vento a 10 m e a 100 m (u, v) do ERA5 para os dias e horas das imagens (exige ~/.cdsapirc),
     um pedido por mês (o CDS limita o tamanho de cada pedido); arquivos em dados/era5/ijmond/.
  3. comparar: para cada câmera, procura o azimute (para onde a câmera aponta) que maximiza a
     concordância de sinal entre lean e a componente do vento na horizontal da imagem
       u_img = |V| cos(vento_vai_para - (azimute + 90°))
     com VALIDAÇÃO CRUZADA POR DIA: o azimute é estimado com metade dos dias e avaliado na outra
     metade (e vice-versa). Teste de permutação: embaralha os ventos entre dias e repete tudo.
     A posição exata das câmeras não é publicada, por isso o azimute é estimado (e conferido no mapa).

Uso (na raiz do repositório):
  python src/s10_ijmond_vento.py inclinacao --base /content/ijmond/ijmond_seg/test
  python src/s10_ijmond_vento.py era5
  python src/s10_ijmond_vento.py comparar
Saída: resultados/IJMOND/{inclinacao.csv, era5_por_imagem.csv, comparacao_*.csv, *.png}
Limitações: ERA5 ~0,25° e horário; pluma pode estar acima de 100 m; câmera oblíqua só vê a componente
transversal do vento; imagens de incidentes (rauwe kooks) podem ter dinâmica própria (calor, explosões).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from comum import RAIZ, carregar_config

LAT, LON = 52.48, 4.60      # Tata Steel IJmuiden / Wijk aan Zee (aprox.)
OUT = RAIZ / "resultados" / "IJMOND"
PADRAO = re.compile(r"^(?P<cam>.+?)__(?P<t>\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})Z_frame_(?P<frame>\d+)")


def lean_mascara(m: np.ndarray, area_min: int, exc_min: float) -> dict:
    m = (m > 0).astype(np.uint8)
    n, rot, st, _ = cv2.connectedComponentsWithStats(m)
    pesos, leans, alturas = [], [], []
    for j in range(1, n):
        a = st[j, cv2.CC_STAT_AREA]
        if a < area_min:
            continue
        ys, xs = np.nonzero(rot == j)
        cov = np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()]))
        ev, evec = np.linalg.eigh(cov)
        exc = float(np.sqrt(1 - ev.min() / ev.max())) if ev.max() > 0 else 0.0
        if exc < exc_min:
            continue
        v = evec[:, np.argmax(ev)]
        if v[1] > 0:          # aponta para cima (y da imagem cresce para baixo)
            v = -v
        pesos.append(a); leans.append(float(v[0])); alturas.append(int(st[j, cv2.CC_STAT_HEIGHT]))
    if not pesos:
        return {"n_comp": 0, "lean": np.nan, "area_px": int(m.sum())}
    return {"n_comp": len(pesos), "lean": float(np.average(leans, weights=pesos)),
            "area_px": int(m.sum()), "area_usada_px": int(sum(pesos))}


def cmd_inclinacao(args) -> None:
    base = Path(args.base)
    linhas = []
    for img in sorted((base / "images").glob("*.jpg")):
        mk = base / "masks" / (img.stem + ".png")
        g = PADRAO.match(img.name)
        if not (g and mk.exists()):
            continue
        m = cv2.imread(str(mk), cv2.IMREAD_GRAYSCALE)
        t = pd.to_datetime(g["t"], format="%Y-%m-%dT%H-%M-%S", utc=True)
        linhas.append({"imagem": img.name, "camera": g["cam"], "t_utc": t.isoformat(), "dia": t.date().isoformat(),
                       "largura": m.shape[1], "altura": m.shape[0]} | lean_mascara(m, args.area_min, args.exc_min))
    df = pd.DataFrame(linhas)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "inclinacao.csv", index=False)
    ok = df.lean.notna()
    print(f"{len(df)} imagens; {ok.sum()} com pluma alongada medida")
    print(df[ok].groupby("camera").agg(imagens=("lean", "size"), dias=("dia", "nunique"),
                                       lean_mediano=("lean", "median")).round(2))


def baixar_dividindo(cliente, req: dict, prefixo: Path) -> list[dict]:
    """Baixa o pedido; se o CDS recusar por tamanho ("cost limits"), divide os dias ao meio e tenta de novo."""
    alvo = prefixo.with_suffix(".nc")
    if alvo.exists():
        return [req]
    try:
        print(f"pedindo {req['year'][0]}-{req['month'][0]} dias {req['day'][0]}..{req['day'][-1]} "
              f"({len(req['day'])} dias x {len(req['time'])} horas)", flush=True)
        cliente.retrieve("reanalysis-era5-single-levels", req, str(alvo))
        return [req]
    except Exception as e:
        if "cost" not in str(e).lower() or len(req["day"]) == 1:
            raise
        meio = len(req["day"]) // 2
        a, b = dict(req, day=req["day"][:meio]), dict(req, day=req["day"][meio:])
        print("  grande demais: dividindo em duas partes", flush=True)
        return (baixar_dividindo(cliente, a, prefixo.with_name(prefixo.name + "a")) +
                baixar_dividindo(cliente, b, prefixo.with_name(prefixo.name + "b")))


def cmd_era5(args) -> None:
    import cdsapi
    import xarray as xr
    df = pd.read_csv(OUT / "inclinacao.csv")
    df = df[df.lean.notna()] if args.so_medidas else df
    t_all = pd.to_datetime(df.t_utc, utc=True).dt.tz_localize(None)
    pasta = RAIZ / "dados" / "era5" / "ijmond"
    pasta.mkdir(parents=True, exist_ok=True)
    # O CDS limita o "custo" de cada pedido (combinações dia x hora x variável): um pedido POR MÊS,
    # só com os dias e as horas (piso e teto da hora de cada imagem) que aparecem nas fotos.
    pedidos = []
    for (ano, mes), g in t_all.groupby([t_all.dt.year, t_all.dt.month]):
        horas = sorted(set(g.dt.floor("h").dt.hour) | set(g.dt.ceil("h").dt.hour % 24))
        req = {"product_type": ["reanalysis"],
               "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind",
                            "100m_u_component_of_wind", "100m_v_component_of_wind"],
               "year": [f"{ano}"], "month": [f"{mes:02d}"], "day": sorted({f"{d:%d}" for d in g}),
               "time": [f"{h:02d}:00" for h in horas],
               "area": [LAT + 0.5, LON - 0.5, LAT - 0.5, LON + 0.5],
               "data_format": "netcdf", "download_format": "unarchived"}
        pedidos += baixar_dividindo(cdsapi.Client(), req, pasta / f"era5_{ano}{mes:02d}")
    (OUT / "requisicoes_era5.json").write_text(json.dumps(pedidos, indent=2))
    dss = [xr.open_dataset(f) for f in sorted(pasta.glob("era5_*.nc"))]
    tdim = "valid_time" if "valid_time" in dss[0].coords else "time"
    ds = xr.concat(dss, dim=tdim).sortby(tdim)
    ds = ds.isel({tdim: ~pd.Index(ds[tdim].values).duplicated()})
    t = pd.to_datetime(df.t_utc, utc=True).dt.tz_localize(None)
    pt = ds.interp(latitude=LAT, longitude=LON)
    p = pt.interp({tdim: xr.DataArray(t.values, dims="i")})
    pn = pt.sel({tdim: xr.DataArray(t.values, dims="i")}, method="nearest")  # se faltar a hora vizinha
    p = p.fillna(pn)
    out = df[["imagem", "camera", "t_utc", "dia"]].copy()
    for alt, (nu, nv) in {"10m": ("u10", "v10"), "100m": ("u100", "v100")}.items():
        u, v = p[nu].values, p[nv].values
        out[f"vel_{alt}"] = np.hypot(u, v)
        out[f"vai_para_{alt}"] = (90 - np.degrees(np.arctan2(v, u))) % 360
    out.to_csv(OUT / "era5_por_imagem.csv", index=False)
    print(f"ERA5 associado a {out.vel_10m.notna().sum()} imagens; vento 10 m mediano {out.vel_10m.median():.1f} m/s")


def concordancia(lean, vel, vai, az):
    u = vel * np.cos(np.radians(vai - (az + 90)))
    return float(np.mean(np.sign(lean) == np.sign(u))), u


def ajustar(d, alt):
    azs = np.arange(0, 360, 5)
    c = [concordancia(d.lean.values, d[f"vel_{alt}"].values, d[f"vai_para_{alt}"].values, a)[0] for a in azs]
    return int(azs[int(np.argmax(c))]), np.array(c)


def avaliar_camera(d, alt, rng, n_perm):
    dias = np.array(sorted(d.dia.unique())); rng.shuffle(dias)
    metades = [set(dias[::2]), set(dias[1::2])]
    acertos, azs = [], []
    for k in (0, 1):
        tr, te = d[d.dia.isin(metades[k])], d[d.dia.isin(metades[1 - k])]
        az, _ = ajustar(tr, alt)
        acertos.append(concordancia(te.lean.values, te[f"vel_{alt}"].values, te[f"vai_para_{alt}"].values, az)[0] * len(te))
        azs.append(az)
    cv = sum(acertos) / len(d)
    # permutação: embaralha o vento ENTRE DIAS (mantém a estrutura dentro do dia) e refaz a validação cruzada
    nulos = []
    por_dia = {k: g.index for k, g in d.groupby("dia")}
    for _ in range(n_perm):
        perm = rng.permutation(list(por_dia))
        vento = d[[f"vel_{alt}", f"vai_para_{alt}"]].copy()
        for a, b in zip(por_dia, perm):
            vb = d.loc[por_dia[b], [f"vel_{alt}", f"vai_para_{alt}"]].median()
            vento.loc[por_dia[a]] = vb.values
        dp = d.copy(); dp[[f"vel_{alt}", f"vai_para_{alt}"]] = vento.values
        ac = []
        for k in (0, 1):
            tr, te = dp[dp.dia.isin(metades[k])], dp[dp.dia.isin(metades[1 - k])]
            az, _ = ajustar(tr, alt)
            ac.append(concordancia(te.lean.values, te[f"vel_{alt}"].values, te[f"vai_para_{alt}"].values, az)[0] * len(te))
        nulos.append(sum(ac) / len(d))
    p = (1 + sum(n >= cv for n in nulos)) / (1 + n_perm)
    return cv, azs, p


def cmd_comparar(args) -> None:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(carregar_config()["projeto"]["semente"])
    inc = pd.read_csv(OUT / "inclinacao.csv"); era = pd.read_csv(OUT / "era5_por_imagem.csv")
    d0 = inc.merge(era[["imagem", "vel_10m", "vai_para_10m", "vel_100m", "vai_para_100m"]], on="imagem")
    d0 = d0[d0.lean.abs() >= args.lean_min]
    res = []
    fig, axs = plt.subplots(1, d0.camera.nunique(), figsize=(5 * d0.camera.nunique(), 4), squeeze=False)
    for ax, (cam, d) in zip(axs[0], d0.groupby("camera")):
        for alt in ("10m", "100m"):
            dd = d[d[f"vel_{alt}"] >= args.vel_min].reset_index(drop=True)
            if dd.dia.nunique() < 4:
                res.append({"camera": cam, "altura_vento": alt, "imagens": len(dd), "dias": dd.dia.nunique(),
                            "obs": "poucos dias: não avaliado"}); continue
            az_todos, curva = ajustar(dd, alt)
            cv, azs, p = avaliar_camera(dd, alt, rng, args.n_perm)
            res.append({"camera": cam, "altura_vento": alt, "imagens": len(dd), "dias": dd.dia.nunique(),
                        "azimute_estimado_todos": az_todos, "azimutes_metades": azs,
                        "concordancia_todos_ajustado": round(float(curva.max()), 3),
                        "concordancia_validacao_cruzada": round(cv, 3), "p_permutacao": round(p, 4)})
            ax.plot(np.arange(0, 360, 5), curva, label=f"vento {alt}")
        ax.axhline(.5, c="gray", lw=.6); ax.set(title=cam, xlabel="azimute testado da câmera (°)",
                                                 ylabel="concordância de sinal", ylim=(0.2, 1)); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "concordancia_vs_azimute.png", dpi=130)
    r = pd.DataFrame(res); r.to_csv(OUT / "comparacao_vento.csv", index=False)
    print(r.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inclinacao"); a.add_argument("--base", required=True)
    a.add_argument("--area-min", type=int, default=400); a.add_argument("--exc-min", type=float, default=0.8)
    e = sub.add_parser("era5")
    e.add_argument("--todas", dest="so_medidas", action="store_false",
                   help="pede ERA5 também para imagens sem inclinação medida (padrão: só as medidas)")
    c = sub.add_parser("comparar"); c.add_argument("--lean-min", type=float, default=0.15)
    c.add_argument("--vel-min", type=float, default=2.0); c.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()
    {"inclinacao": cmd_inclinacao, "era5": cmd_era5, "comparar": cmd_comparar}[args.cmd](args)


if __name__ == "__main__":
    main()
