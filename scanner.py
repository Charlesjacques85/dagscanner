"""Dagelijkse aandelenscanner: maakt site/index.html met een ranglijst."""
import datetime as dt
import html
import pathlib
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Pas deze lijsten gerust aan (Yahoo Finance-symbolen).
EUROPA = """ASML.AS INGA.AS ADYEN.AS BESI.AS NN.AS PHIA.AS AD.AS SHELL.AS PRX.AS HEIA.AS
SAP.DE SIE.DE ALV.DE DTE.DE BAS.DE BMW.DE MBG.DE IFX.DE
MC.PA OR.PA TTE.PA AIR.PA SU.PA BNP.PA SAN.PA
NESN.SW NOVN.SW ROG.SW UBSG.SW NOVO-B.CO SAN.MC ITX.MC ENEL.MI ISP.MI
AZN.L HSBA.L SHEL.L BP.L ULVR.L""".split()
VS = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD MU INTC NFLX CRM ORCL ADBE
QCOM PLTR UBER JPM BAC GS V MA XOM CVX LLY UNH JNJ PFE WMT COST HD
KO PEP MCD NKE DIS BA CAT""".split()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / down)


def analyse(df):
    """Geeft de indicatoren terug, of None bij te weinig data."""
    df = df.dropna(subset=["Close"])
    if len(df) < 210:
        return None
    c = df["Close"]
    return dict(datum=df.index[-1].date(), koers=c.iloc[-1], rsi=rsi(c, 2).iloc[-1],
                sma5=c.rolling(5).mean().iloc[-1], sma200=c.rolling(200).mean().iloc[-1])


def cijfers_binnenkort(datums, vandaag):
    """True als er cijfers zijn vandaag of binnen 2 werkdagen."""
    return any(d >= vandaag and np.busday_count(vandaag, d) <= 2 for d in datums)


def cijferdatums(ticker):
    """Verwachte cijferdatums, of None als Yahoo ze niet geeft."""
    try:
        import yfinance as yf

        return yf.Ticker(ticker).calendar.get("Earnings Date") or None
    except Exception:
        return None


def tabel(titel, rijen):
    body = "".join(
        f"<tr><td><b>{html.escape(t)}</b><br><small>{a['koers']:.2f} · {a['datum']:%d-%m}</small></td>"
        f"<td class=s>{a['rsi']:.0f}{' ●' if a['rsi'] < 10 else ''}</td>"
        f"<td>{a['sma5']:.2f}</td><td><small>{a['cijfers']}</small></td></tr>"
        for t, a in rijen
    ) or "<tr><td colspan=4>Geen aandelen boven het 200-daags gemiddelde.</td></tr>"
    return (f"<h2>{titel}</h2><table><tr><th>Aandeel</th><th>RSI(2)</th>"
            f"<th>SMA5</th><th>Cijfers</th></tr>{body}</table>")


def pagina(data, vandaag, haal_cijfers=cijferdatums):
    delen, gemist, overgeslagen, bruikbaar = [], [], [], 0
    for titel, lijst in (("Europa", EUROPA), ("VS", VS)):
        rijen = []
        for t in lijst:
            a = analyse(data[t][data[t].index.date < vandaag]) if t in data else None
            # Sla ontbrekende of verouderde koersen over.
            if a is None or (vandaag - a["datum"]).days > 5:
                gemist.append(t)
                continue
            bruikbaar += 1
            if a["koers"] > a["sma200"]:  # filter: alleen stijgende lange trend
                rijen.append((t, a))
        rijen.sort(key=lambda x: x[1]["rsi"])
        top = []
        for t, a in rijen:
            if len(top) == 10:
                break
            datums = haal_cijfers(t)
            if datums and cijfers_binnenkort(datums, vandaag):
                overgeslagen.append(t)
                continue
            a["cijfers"] = "niet binnenkort" if datums else "onbekend, controleer"
            top.append((t, a))
        delen.append(tabel(f"{titel}: top 10", top))
    if not bruikbaar:
        raise SystemExit("Geen bruikbare koersdata; pagina niet bijgewerkt.")
    return f"""<!doctype html><html lang=nl><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Dagscanner</title>
<style>body{{font-family:system-ui;margin:16px;color-scheme:light dark}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:left;padding:8px 4px;border-bottom:1px solid #8884}}.s{{font-size:1.3em;font-weight:700}}</style>
<h1>Dagscanner {vandaag:%d-%m-%Y}</h1>
<p>Alleen aandelen boven het 200-daags gemiddelde, laagste RSI(2) eerst.<br>
● = RSI(2) onder 10 (instapsignaal). Uitstap: slotkoers boven SMA5 (de waarde verandert dagelijks).<br>
Geen koopadvies; niet getest op rendement.</p>
{''.join(delen)}
<p><small>Overgeslagen wegens cijfers: {', '.join(overgeslagen) or 'geen'}<br>
Niet meegenomen: {', '.join(gemist) or 'geen'}</small></p></html>"""


def main():
    import yfinance as yf

    data = yf.download(EUROPA + VS, period="2y", group_by="ticker", auto_adjust=True, progress=False)
    beschikbaar = {t: data[t] for t in EUROPA + VS if t in data.columns.get_level_values(0)}
    vandaag = dt.datetime.now(ZoneInfo("Europe/Amsterdam")).date()
    uit = pagina(beschikbaar, vandaag)
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(uit, encoding="utf-8")


if __name__ == "__main__":
    main()
