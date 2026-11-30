"""Etapa 7 — ERA5: download, extração e associação espaço-temporal às imagens.

Requer conta Copernicus CDS e ~/.cdsapirc. Uso:
  python src/s07_era5.py baixar  --video VIDEO_ID
  python src/s07_era5.py associar --video VIDEO_ID

Convenções (verifique sempre):
  * u10 = componente zonal (+ para LESTE); v10 = meridional (+ para NORTE); unidade m/s.
  * Direção meteorológica "de onde vem" = (270 - deg(atan2(v,u))) mod 360.
  * Direção PARA onde o ar vai (comparável ao deslocamento da pluma) = (90 - deg(atan2(v,u))) mod 360.
  * ERA5 é horário e ~0,25° (~28 km): representa escala de grade, não o microambiente local.
  * t2m em kelvin (convertido para °C).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from comum import RAIZ, carregar_config, novo_experimento, registrar


def baixar(cfg: dict, meta: pd.Series, q: pd.DataFrame) -> None:
    import cdsapi
    e = cfg["era5"]
    t = pd.to_datetime(q["t_utc"], utc=True, format="ISO8601")
    t0, t1 = t.min().floor("h"), t.max().ceil("h")
    datas = pd.date_range(t0.normalize(), t1.normalize(), freq="D")
    lat, lon, m = float(meta["lat_camera"]), float(meta["lon_camera"]), e["margem_graus"]
    req = {"product_type": ["reanalysis"], "variable": e["variaveis"],
           "year": sorted({f"{d:%Y}" for d in datas}), "month": sorted({f"{d:%m}" for d in datas}),
           "day": sorted({f"{d:%d}" for d in datas}),
           "time": [f"{h:02d}:00" for h in range(24)],
           "area": [lat + m, lon - m, lat - m, lon + m],  # N, W, S, E
           "data_format": "netcdf", "download_format": "unarchived"}
    if e["niveis_hpa"]:
        req["pressure_level"] = [str(n) for n in e["niveis_hpa"]]
    alvo = RAIZ / e["arquivo"]
    alvo.parent.mkdir(parents=True, exist_ok=True)
    cdsapi.Client().retrieve(e["produto"], req, str(alvo))
    exp_id, pasta = novo_experimento(cfg, "era5", f"Download ERA5 {meta['video_id']}")
    (pasta / "requisicao_era5.json").write_text(json.dumps(req, indent=2))
    registrar(cfg, exp_id, "era5", "download", {}, [e["arquivo"]])


def associar(cfg: dict, meta: pd.Series, q: pd.DataFrame) -> pd.DataFrame:
    import xarray as xr
    e = cfg["era5"]
    ds = xr.open_dataset(RAIZ / e["arquivo"])
    tdim = "valid_time" if "valid_time" in ds.coords else "time"
    nivel = None
    for c in ("pressure_level", "level"):
        if c in ds.dims:
            nivel = float(e["niveis_hpa"][0]) if e["niveis_hpa"] else float(ds[c].max())
            ds = ds.sel({c: nivel})
    nu, nv = ("u10", "v10") if "u10" in ds else ("u", "v")
    lat, lon = float(meta["lat_camera"]), float(meta["lon_camera"])
    t = pd.to_datetime(q["t_utc"], utc=True, format="ISO8601").dt.tz_convert("UTC").dt.tz_localize(None)
    sel = {"latitude": lat, "longitude": lon}
    if e["metodo_associacao"] == "interpolacao":  # bilinear no espaço, linear no tempo
        pts = ds.interp(**sel, method="linear").interp({tdim: xr.DataArray(t.values, dims="quadro")})
    else:                                          # célula e hora mais próximas
        pts = ds.sel(**sel, method="nearest").sel({tdim: xr.DataArray(t.values, dims="quadro")}, method="nearest")
    u, v = pts[nu].values, pts[nv].values
    fora = (t < pd.Timestamp(ds[tdim].values.min())) | (t > pd.Timestamp(ds[tdim].values.max()))
    if fora.any():
        raise ValueError(f"{int(fora.sum())} quadros fora do período do arquivo ERA5: baixe de novo")
    out = q[["quadro", "t_utc"]].copy()
    out["u10_ms"], out["v10_ms"] = u, v
    out["vento_ms"] = np.hypot(u, v)
    out["vento_vem_de_graus"] = (270 - np.degrees(np.arctan2(v, u))) % 360
    out["vento_vai_para_graus"] = (90 - np.degrees(np.arctan2(v, u))) % 360
    if "t2m" in pts:
        out["t2m_C"] = pts["t2m"].values - 273.15
    out["era5_metodo"] = e["metodo_associacao"]
    out["era5_nivel"] = "10 m" if nu == "u10" else f"{nivel:.0f} hPa"
    if "t" in pts and "t2m" not in pts:
        out["t_nivel_C"] = pts["t"].values - 273.15
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["baixar", "associar"])
    ap.add_argument("--video", required=True)
    args = ap.parse_args()
    cfg = carregar_config()
    meta = pd.read_csv(RAIZ / cfg["caminhos"]["metadados_videos"], dtype=str).set_index("video_id", drop=False).loc[args.video]
    q = pd.read_csv(RAIZ / cfg["caminhos"]["quadros"] / args.video / "quadros.csv")
    if args.acao == "baixar":
        baixar(cfg, meta, q)
    else:
        out = associar(cfg, meta, q)
        dest = RAIZ / cfg["caminhos"]["resultados"] / args.video / "era5_por_quadro.csv"
        out.to_csv(dest, index=False)
        print(f"salvo {dest}")


if __name__ == "__main__":
    main()
