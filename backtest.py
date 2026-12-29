"""Test de regels van de Handel-tab op 10 jaar dagkoersen. Schrijft backtest.md."""
import pathlib

import numpy as np
import pandas as pd

import scanner as s

KOSTEN = 0.15  # procent per kant: spread en provisie; vaste DEGIRO-kosten komen er nog bij


def kolommen(df):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    c, h, low = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
    v = c.diff()
    op, neer = v.clip(lower=0).ewm(alpha=.5, adjust=False).mean(), (-v.clip(upper=0)).ewm(alpha=.5, adjust=False).mean()
    uit = pd.DataFrame(dict(o=df["Open"], h=h, l=low, c=c))
    # Alles met shift: 's ochtends is alleen het slot van gisteren bekend.
    uit["rsi"] = (100 - 100 / (1 + op / neer.replace(0, np.nan))).fillna(100).shift()
    uit["boven"] = (c > c.rolling(200).mean()).shift(fill_value=False)
    uit["sma5"], uit["atr"], uit["vorig"] = c.rolling(5).mean().shift(), (tr.rolling(14).mean() / c).shift(), c.shift()
    uit["sma5nu"] = c.rolling(5).mean()
    return uit.iloc[210:]


def trades(k, t):
    """Per signaaldag de uitkomst in procenten na kosten, voor drie manieren van verkopen."""
    gap = k["o"] / k["vorig"] - 1
    sig = k[(k["rsi"] < 10) & k["boven"] & (gap <= .005) & (gap >= -k["atr"]) & (k["o"] < k["sma5"])]
    plek = {d: i for i, d in enumerate(k.index)}
    uit = []
    for d, r in sig.iterrows():
        stop = r["o"] * (1 - r["atr"])
        dag = stop if r["l"] <= stop else r["sma5"] if r["h"] >= r["sma5"] else r["c"]
        i = plek[d]
        rest = k.iloc[i:i + 11]
        klaar = rest[rest["c"] > rest["sma5nu"]]
        uit.append((d, t, r["rsi"], dag / r["o"], r["c"] / r["o"], (klaar if len(klaar) else rest)["c"].iloc[0 if len(klaar) else -1] / r["o"]))
    return uit


def regel(naam, x):
    x = (x - 1) * 100 - 2 * KOSTEN
    if not len(x):
        return f"| {naam} | 0 | | | | |"
    winst, verlies = x[x > 0].sum(), -x[x <= 0].sum()
    return f"| {naam} | {len(x)} | {100 * (x > 0).mean():.0f}% | {x.mean():+.2f}% | {x.min():+.1f}% | {winst / verlies if verlies else float('inf'):.2f} |"


def rapport(data):
    alle, basis = [], []
    for markt, lijst in (("Europa", s.EUROPA), ("VS", s.VS)):
        ix = data[s.INDEX[markt]]["Close"].dropna()
        goed = (ix >= ix.rolling(200).mean()).shift(fill_value=False)
        for t in lijst:
            if t not in data:
                continue
            k = kolommen(data[t])
            k = k[goed.reindex(k.index).ffill().fillna(False).astype(bool)]
            alle += trades(k, t)
            basis.append(k["c"] / k["o"])
    d = pd.DataFrame(alle, columns=["d", "t", "rsi", "dag", "slot", "dagen"]).sort_values(["d", "rsi"]).groupby("d").head(5)
    kop = "| Verkoopregel | Trades | Winst | Gemiddeld per trade | Slechtste | Winstfactor |\n|---|---|---|---|---|---|"
    midden = d["d"].quantile(.5)
    uit = ["# Backtest Handel-tab", f"{d['d'].min():%d-%m-%Y} tot {d['d'].max():%d-%m-%Y}. Na {2 * KOSTEN:.2f}% kosten per trade, zonder vaste DEGIRO-kosten.\n"]
    for titel, deel in (("Hele periode", d), ("Eerste helft", d[d["d"] <= midden]), ("Tweede helft", d[d["d"] > midden])):
        uit += [f"## {titel}", kop, regel("Zelfde dag: winst- en verliesgrens", deel["dag"]), regel("Zelfde dag: altijd bij het slot", deel["slot"]),
                regel("Enkele dagen: slot boven 5-daags (max. 11)", deel["dagen"]), ""]
    uit += ["## Ter vergelijking", kop, regel("Elke dag elk aandeel, open tot slot", pd.concat(basis)), "",
            "Let op: de lijst bevat bedrijven die nu groot zijn, dus de uitkomst is te gunstig. Raakt een dag beide grenzen, dan telt verlies."]
    return "\n".join(uit)


def main():
    import yfinance as yf

    alle = s.EUROPA + s.VS + list(s.INDEX.values())
    data = yf.download(alle, period="10y", group_by="ticker", auto_adjust=True, progress=False, threads=False)
    tekst = rapport({t: data[t] for t in alle if t in data.columns.get_level_values(0)})
    pathlib.Path("backtest.md").write_text(tekst, encoding="utf-8")
    print(tekst)


if __name__ == "__main__":
    main()
