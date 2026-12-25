"""Dagelijkse aandelenscanner: maakt site/index.html met een ranglijst."""
import datetime as dt
import html
import pathlib
from zoneinfo import ZoneInfo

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
    """Geeft indicatoren en score (0-100) terug, of None bij te weinig data."""
    df = df.dropna(subset=["Close", "High", "Low", "Volume"])
    if len(df) < 210:
        return None
    c, h, low, v = df["Close"], df["High"], df["Low"], df["Volume"]
    r = rsi(c)
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
    atr_pct = tr.rolling(14).mean().iloc[-1] / c.iloc[-1] * 100
    vol_ratio = v.iloc[-1] / v.iloc[-21:-1].mean()

    score = 0.0
    score += max(0, min(1, (50 - r.iloc[-1]) / 20)) * 35          # RSI: vol punten bij <= 30
    score += 15 if c.iloc[-1] > sma200.iloc[-1] else 0            # lange trend
    score += 10 if sma50.iloc[-1] > sma200.iloc[-1] else 0
    score += 20 if hist.iloc[-1] > hist.iloc[-2] else 0           # MACD draait omhoog
    score += max(0, min(1, vol_ratio - 1)) * 10                   # extra volume
    score += max(0, min(1, (atr_pct - 1) / 2)) * 10               # beweeglijkheid

    return dict(datum=df.index[-1].date(), koers=c.iloc[-1], rsi=r.iloc[-1],
                trend="boven" if c.iloc[-1] > sma200.iloc[-1] else "onder",
                macd="omhoog" if hist.iloc[-1] > hist.iloc[-2] else "omlaag",
                volume=vol_ratio, atr=atr_pct, score=score)


def tabel(titel, rijen):
    body = "".join(
        f"<tr><td><b>{html.escape(t)}</b><br><small>{a['koers']:.2f} · {a['datum']:%d-%m}</small></td>"
        f"<td class=s>{a['score']:.0f}</td><td>{a['rsi']:.0f}</td>"
        f"<td><small>SMA200: {a['trend']}<br>MACD: {a['macd']}<br>"
        f"vol {a['volume']:.1f}x · ATR {a['atr']:.1f}%</small></td></tr>"
        for t, a in rijen
    )
    return f"<h2>{titel}</h2><table><tr><th>Aandeel</th><th>Score</th><th>RSI</th><th>Signalen</th></tr>{body}</table>"


def pagina(data, vandaag):
    delen, gemist = [], []
    for titel, lijst in (("Europa", EUROPA), ("VS", VS)):
        rijen = []
        for t in lijst:
            a = analyse(data[t][data[t].index.date < vandaag]) if t in data else None
            # Sla ontbrekende of verouderde koersen over.
            if a is None or (vandaag - a["datum"]).days > 5:
                gemist.append(t)
                continue
            rijen.append((t, a))
        rijen.sort(key=lambda x: x[1]["score"], reverse=True)
        delen.append(tabel(f"{titel}: top 10", rijen[:10]))
    return f"""<!doctype html><html lang=nl><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Dagscanner</title>
<style>body{{font-family:system-ui;margin:16px;color-scheme:light dark}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:left;padding:8px 4px;border-bottom:1px solid #8884}}.s{{font-size:1.4em;font-weight:700}}</style>
<h1>Dagscanner {vandaag:%d-%m-%Y}</h1>
<p>Signalen op slotkoersen. Geen koopadvies; niet getest op rendement.</p>
{''.join(delen)}
<p><small>Niet meegenomen: {', '.join(gemist) or 'geen'}</small></p></html>"""


def main():
    import yfinance as yf

    data = yf.download(EUROPA + VS, period="2y", group_by="ticker", auto_adjust=True, progress=False)
    beschikbaar = {t: data[t] for t in EUROPA + VS if t in data.columns.get_level_values(0)}
    vandaag = dt.datetime.now(ZoneInfo("Europe/Amsterdam")).date()
    uit = pagina(beschikbaar, vandaag)
    if "<td class=s>" not in uit:
        raise SystemExit("Geen bruikbare koersdata; pagina niet bijgewerkt.")
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(uit, encoding="utf-8")


if __name__ == "__main__":
    main()
