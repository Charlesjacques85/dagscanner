"""Haalt de actuele (vertraagde) koersen op en schrijft live.json, bedragen in euro."""
import datetime as dt
import json
import pathlib
from zoneinfo import ZoneInfo

import pandas as pd

import scanner as s

NL = ZoneInfo("Europe/Amsterdam")


def symbolen():
    toek = s.toekomst_data()
    alle = s.EUROPA + s.VS + s.EXTRA + list(s.FONDSEN) + s.volglijst() + [k["t"] for k in toek["eerder"] + toek["bedrijven"]]
    return [t for t in dict.fromkeys(alle) if not t.endswith("-EUR")]


def munt(t):
    return s.MUNT_PER_SYMBOOL.get(t) or (s.MUNT.get(t.rsplit(".", 1)[1]) if "." in t else "USD")


def slot(data, t):
    if t not in data.columns.get_level_values(0):
        return pd.Series(dtype=float)
    return data[t]["Close"].dropna()


def koersen(kwartier, dagen, tickers):
    """{symbool: {p, vorig, tijd}}; alleen wat een koers en een vorige slotkoers heeft."""
    uit = {}
    for t in tickers:
        nu, eerder = slot(kwartier, t), slot(dagen, t)
        if nu.empty or eerder.empty:
            continue
        tijd = nu.index[-1]
        tijd = (tijd.tz_localize("UTC") if tijd.tzinfo is None else tijd).tz_convert(NL)
        eerder = eerder[[d.date() < tijd.date() for d in eerder.index]]
        if eerder.empty:
            continue
        p, vorig, m = float(nu.iloc[-1]), float(eerder.iloc[-1]), munt(t)
        if t.endswith(".L"):
            p, vorig = p / 100, vorig / 100  # pence
        if m != "EUR":
            paar = f"EUR{m}=X"
            wissel_nu, wissel_eerder = slot(kwartier, paar), slot(dagen, paar)
            wissel_eerder = wissel_eerder[[d.date() < tijd.date() for d in wissel_eerder.index]]
            if wissel_nu.empty or wissel_eerder.empty:
                continue
            p, vorig = p / float(wissel_nu.iloc[-1]), vorig / float(wissel_eerder.iloc[-1])
        uit[t] = dict(p=round(p, 6), vorig=round(vorig, 6), tijd=tijd.isoformat(timespec="minutes"))
    return uit


def main():
    import yfinance as yf

    tickers = symbolen()
    alle = tickers + [f"EUR{m}=X" for m in s.WISSEL]
    kwartier = yf.download(alle, period="5d", interval="15m", group_by="ticker", auto_adjust=False, progress=False, threads=False)
    dagen = yf.download(alle, period="10d", group_by="ticker", auto_adjust=False, progress=False, threads=False)
    uit = koersen(kwartier, dagen, tickers)
    if len(uit) < len(tickers) // 2:
        raise SystemExit(f"Te weinig koersen ({len(uit)} van {len(tickers)}); oude live.json blijft staan.")
    pathlib.Path("live.json").write_text(json.dumps(dict(opgehaald=dt.datetime.now(NL).isoformat(timespec="minutes"), k=uit),
                                                    separators=(",", ":")), encoding="utf-8")
    print(len(uit), "koersen")


if __name__ == "__main__":
    main()
