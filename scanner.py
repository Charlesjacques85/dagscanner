"""Dagelijkse aandelenscanner: maakt site/index.html met een ranglijst."""
import datetime as dt
import functools
import json
import pathlib
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# Pas deze lijsten gerust aan (Yahoo Finance-symbolen).
EUROPA = """ASML.AS INGA.AS ADYEN.AS BESI.AS NN.AS PHIA.AS AD.AS SHELL.AS PRX.AS HEIA.AS
SAP.DE SIE.DE ALV.DE DTE.DE BAS.DE BMW.DE MBG.DE IFX.DE
MC.PA OR.PA TTE.PA AIR.PA SU.PA BNP.PA SAN.PA
NESN.SW NOVN.SW ROG.SW UBSG.SW NOVO-B.CO SAN.MC ITX.MC ENEL.MI ISP.MI
AZN.L HSBA.L BP.L RHM.DE HO.PA BA.L LDO.MI UNA.AS IBE.MC ENGI.PA KPN.AS AKZA.AS""".split()
VS = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD MU INTC NFLX CRM ORCL ADBE
QCOM PLTR UBER JPM BAC GS V MA XOM CVX LLY UNH JNJ PFE WMT COST HD
KO PEP MCD NKE DIS BA CAT PG NEE DUK LIN TM LMT RTX NOC GD""".split()


# Sectoren voor het voorstel. Tech, defensie en financieel doen pas mee als hun
# aandeel in de portefeuille onder het maximum zakt (zie MAXIMUM in de pagina).
SECTOREN = {
    "Technologie": "ASML.AS BESI.AS SAP.DE IFX.DE AAPL MSFT NVDA AVGO AMD QCOM ADBE CRM ORCL",
    "Defensie": "RHM.DE HO.PA BA.L LDO.MI LMT RTX NOC GD",
    "Financieel": "INGA.AS NN.AS ALV.DE BNP.PA SAN.MC JPM BAC V MA",
    "Dagelijkse consumptie": "AD.AS HEIA.AS NESN.SW UNA.AS WMT COST KO PEP PG",
    "Zorg": "NOVN.SW ROG.SW NOVO-B.CO SAN.PA LLY UNH JNJ PFE",
    "Energie": "SHELL.AS BP.L TTE.PA XOM CVX",
    "Nutsbedrijven": "IBE.MC ENEL.MI ENGI.PA NEE DUK",
    "Luxe en duurzame consumptie": "MC.PA BMW.DE MBG.DE ITX.MC TM HD MCD NKE",
    "Telecom": "DTE.DE KPN.AS",
    "Grondstoffen": "BAS.DE AKZA.AS LIN",
}
SECTOR = {t: sector for sector, lijst in SECTOREN.items() for t in lijst.split()}
WERELD = "VWCE.DE"  # wereld-ETF
BTC = "BTC-EUR"
INDEX = {"Europa": "^STOXX50E", "VS": "^GSPC"}
WAARSCHUWING = ("warning", "downgrade", "investigation", "lawsuit", "fraud", "probe",
                "share offering", "cuts guidance", "lowers guidance", "recall", "plunge")


def instapscore(a):
    """0-100 voor de lange termijn: stijgende trend met een terugval."""
    terugval = max(0, min(1, (60 - a["rsi14"]) / 30)) * 60
    korting = max(0, min(1, a["onder_top"] / 15)) * 40
    return round(terugval + korting)


EXTRA = ["ARCC", "BNGO", "VOYG"]  # alleen voor de fundamentele beoordeling


# Instrumenten buiten de aandelenlijst: symbool -> (naam, groep).
# Groepen: 0 breed, 1 defensie, 2 halfgeleiders, 3 AI, 4 goud, 5 aandeel, 6 crypto.
FONDSEN = {
    "IUSA.AS": ("iShares Core S&P 500", 0), "IQQY.DE": ("iShares Core MSCI Europe", 0),
    "VWCE.DE": ("Vanguard FTSE All-World", 0), "ASWC.DE": ("Future of Defence", 1),
    "SEC0.DE": ("iShares Global Semiconductors", 2), "XAIX.DE": ("Xtrackers AI and Big Data", 3),
    "4GLD.DE": ("Xetra-Gold", 4), "BTC-EUR": ("Bitcoin", 6),
    "VWRL.AS": ("Vanguard FTSE All-World Dist", 0), "IAEX.AS": ("iShares AEX", 0),
    "ICGA.DE": ("iShares MSCI China", 0), "QDV5.DE": ("iShares MSCI India", 0),
    "HDLV.MI": ("Invesco Euro Stoxx High Dividend", 0), "QDVG.DE": ("iShares S&P 500 Health Care", 0),
    "5J50.DE": ("iShares Global Aerospace and Defence", 1), "AMG.AS": ("AMG Critical Materials", 5),
    "BRK-B": ("Berkshire Hathaway", 5), "VZ": ("Verizon", 5), "EOSE": ("Eos Energy", 5),
    "AWHD.DE": ("Amundi All World High Dividend", 0),
    "NKT.CO": ("NKT", 5), "LEU": ("Centrus Energy", 5), "ARCAD.AS": ("Arcadis", 5),
    "PRCT": ("PROCEPT BioRobotics", 5), "UMI.BR": ("Umicore", 5),
}
# Sectoren voor aandelen die niet in het voorstel zitten.
OVERIGE_SECTOREN = {
    "AZN.L": "Zorg", "BNGO": "Zorg", "PHIA.AS": "Zorg", "ARCC": "Financieel", "ADYEN.AS": "Financieel",
    "UBSG.SW": "Financieel", "HSBA.L": "Financieel", "ISP.MI": "Financieel", "GS": "Financieel",
    "VOYG": "Defensie", "BA": "Industrie", "CAT": "Industrie", "SIE.DE": "Industrie", "AIR.PA": "Industrie",
    "SU.PA": "Industrie", "GOOGL": "Technologie", "META": "Technologie", "MU": "Technologie",
    "INTC": "Technologie", "PLTR": "Technologie", "PRX.AS": "Technologie", "AMZN": "Luxe en duurzame consumptie",
    "TSLA": "Luxe en duurzame consumptie", "DIS": "Luxe en duurzame consumptie",
    "NFLX": "Luxe en duurzame consumptie", "UBER": "Luxe en duurzame consumptie",
    "OR.PA": "Dagelijkse consumptie", "ULVR.L": "Dagelijkse consumptie",
    "NKT.CO": "Industrie", "LEU": "Energie", "ARCAD.AS": "Industrie", "PRCT": "Zorg", "UMI.BR": "Grondstoffen",
}
WISSEL = ["USD", "GBP", "CHF", "DKK", "SEK"]
# Afwijkende noteringsmunt.
MUNT_PER_SYMBOOL = {}
MUNT = {"BR": "EUR", "AS": "EUR", "DE": "EUR", "PA": "EUR", "MC": "EUR", "MI": "EUR",
        "SW": "CHF", "CO": "DKK", "ST": "SEK", "L": "GBP"}


def volglijst():
    """Extra symbolen uit volglijst.txt (een per regel), als dat bestand bestaat."""
    pad = pathlib.Path("volglijst.txt")
    if not pad.exists():
        return []
    regels = (r.split("#")[0].strip().upper() for r in pad.read_text(encoding="utf-8").splitlines())
    return [r for r in regels if re.fullmatch(r"[A-Z0-9.\-]{1,15}", r)]


def naar_euro(data, ticker, vandaag):
    """Slotkoersen in euro, of None zonder verse koers of wisselkoers."""
    if ticker not in data:
        return None
    c = data[ticker]["Close"].dropna()
    c = c[c.index.date < vandaag]
    if c.empty or (vandaag - c.index[-1].date()).days > 5:
        return None
    if ticker.endswith("-EUR"):
        return c
    munt = MUNT_PER_SYMBOOL.get(ticker) or (MUNT.get(ticker.rsplit(".", 1)[1]) if "." in ticker else "USD")
    if munt == "EUR":
        return c
    paar = f"EUR{munt}=X"
    if munt is None or paar not in data:
        return None
    koers = data[paar]["Close"].dropna()
    koers = koers.reindex(koers.index.union(c.index)).ffill().reindex(c.index)
    if ticker.endswith(".L"):
        c = c / 100  # Londen noteert in pence
    uit = (c / koers).dropna()
    return uit if len(uit) else None


def verloop(c):
    """Koers in euro met verandering over dag, maand en jaar in procenten."""
    laatste, datum = c.iloc[-1], c.index[-1]

    def sinds(eerder):
        return round(float((laatste / eerder.iloc[-1] - 1) * 100), 2) if len(eerder) else None

    begin_maand = datum.replace(day=1).normalize()
    return dict(p=round(float(laatste), 6), dat=f"{datum:%Y-%m-%d}", d=sinds(c.iloc[:-1]), m=sinds(c[c.index < begin_maand]),
                j=sinds(c[c.index < begin_maand.replace(month=1)]))


def historie(data, tickers, vandaag):
    """Koersen in euro voor de grafiek: per dag (13 maanden), per week (5 jaar), daarvoor per maand."""
    reeksen = {t: c for t in tickers if (c := naar_euro(data, t, vandaag)) is not None}
    if not reeksen:
        return dict(d=[], p={})
    dagen = pd.DatetimeIndex(sorted(set().union(*(c.index for c in reeksen.values()))))
    dagen = dagen[dagen.dayofweek < 5]
    eind = dagen[-1]
    recent = eind - pd.DateOffset(months=13)
    midden = eind - pd.DateOffset(months=62)
    reeks = dagen.to_series()
    oud, tussen = reeks[reeks < midden], reeks[(reeks >= midden) & (reeks < recent)]
    punten = pd.DatetimeIndex(list(oud.groupby(oud.index.to_period("M")).max())
                              + list(tussen.groupby(tussen.index.to_period("W")).max())
                              + list(reeks[reeks >= recent]))
    koersen = {}
    for t, c in reeksen.items():
        r = c.reindex(c.index.union(punten)).ffill().reindex(punten)
        koersen[t] = [None if pd.isna(x) else float(f"{x:.5g}") for x in r]
    return dict(d=[f"{d:%Y-%m-%d}" for d in punten], p=koersen)


# Tabblad Toekomst: de teksten staan in toekomst.json en worden wekelijks bijgewerkt.
TOEKOMST_BESTAND = pathlib.Path(__file__).with_name("toekomst.json")
VRAAG = ("Toenemend", "Stabiel", "Onzeker", "Afnemend")


def lees_toekomst():
    """Leest en controleert toekomst.json; een fout geeft een ValueError."""
    d = json.loads(TOEKOMST_BESTAND.read_text(encoding="utf-8"))
    dt.datetime.strptime(d["stand"], "%d-%m-%Y")
    if not isinstance(d["wijzigingen"], str) or len(d["bedrijven"]) != 5:
        raise ValueError("wijzigingen (tekst) en precies 5 bedrijven zijn verplicht")
    for k in d["bedrijven"] + d["eerder"]:
        if not re.fullmatch(r"[A-Z0-9\-]{1,10}(\.(AS|BR|PA|DE|MI|MC|SW|CO|ST|L))?", k["t"]):
            raise ValueError(f"onbekend symbool of onbekende beurs: {k['t']}")
        if not all(isinstance(k[x], str) and k[x] for x in ("naam", "sector")):
            raise ValueError(f"naam of sector ontbreekt: {k['t']}")
    for k in d["bedrijven"]:
        for x in ("zoek", "beurs", "thema", "komt", "rol", "vraag", "waarom", "volg", "risico"):
            if not (isinstance(k[x], str) and k[x]):
                raise ValueError(f"veld {x} ontbreekt: {k['t']}")
        if k["vraag"] not in VRAAG:
            raise ValueError(f"vraag moet een van {VRAAG} zijn: {k['t']}")
        if not k["bron"] or not all(len(b) == 2 and str(b[1]).startswith("https://") for b in k["bron"]):
            raise ValueError(f"minstens een https-bron nodig: {k['t']}")
    return d


def toekomst_data():
    """Als lees_toekomst, maar een kapot bestand breekt de pagina niet."""
    try:
        return lees_toekomst()
    except Exception as e:
        print("toekomst.json niet gebruikt:", e)
        return dict(stand="", wijzigingen="", bedrijven=[], eerder=[])


def toekomst(data, bedrijven, haal_nieuws, info):
    """Vaste teksten, aangevuld met beurswaarde en recent nieuws."""
    uit = []
    for item in bedrijven:
        kaart = dict(item, waarde=None, nieuws=[])
        try:
            i = info(item["t"]) or {}
            waarde, munt = i.get("marketCap"), i.get("currency")
            if waarde and munt and munt != "EUR":
                koers = data[f"EUR{munt}=X"]["Close"].dropna()
                waarde = waarde / koers.iloc[-1]
            if waarde:
                kaart["waarde"] = round(float(waarde) / 1e9, 1)
            termen = [r"(?i:\b" + re.escape(kaart["zoek"]) + r")"]
            kaart["nieuws"] = [n for n in haal_nieuws(item["t"]) if over_bedrijf(n[1], termen)]
        except Exception:
            pass
        uit.append(kaart)
    return uit


def dividenden(data, tickers, vandaag):
    """Bruto dividend per stuk in euro, op de ex-dividenddatum."""
    uit = {}
    for t in tickers:
        if t not in data or "Dividends" not in data[t]:
            continue
        d = data[t]["Dividends"].dropna()
        d = d[(d > 0) & (d.index.date < vandaag)]
        if d.empty:
            continue
        munt = MUNT_PER_SYMBOOL.get(t) or (MUNT.get(t.rsplit(".", 1)[1]) if "." in t else "USD")
        if t.endswith(".L"):
            d = d / 100  # pence
        if munt != "EUR":
            paar = f"EUR{munt}=X"
            if munt is None or paar not in data:
                continue
            koers = data[paar]["Close"].dropna()
            d = (d / koers.reindex(koers.index.union(d.index)).ffill().reindex(d.index)).dropna()
        uit[t] = [[f"{dag:%Y-%m-%d}", round(float(x), 5)] for dag, x in d.items()]
    return uit


def fundamenteel(info):
    """(score 0-100 of None, [[label, waarde]]). Vuistregels; ontbrekende cijfers tellen niet mee."""
    def punten(v, slecht, goed):
        return max(0, min(1, (v - slecht) / (goed - slecht))) * 100

    delen, cijfers = [], []
    for sleutel, label, slecht, goed, fmt in (
            ("forwardPE", "Koers-winst", 30, 10, "{:.1f}"),
            ("returnOnEquity", "Rendement eigen verm.", 0, 0.20, "{:.0%}"),
            ("profitMargins", "Winstmarge", 0, 0.20, "{:.0%}"),
            ("revenueGrowth", "Omzetgroei", 0, 0.15, "{:.0%}"),
            ("debtToEquity", "Schuld / eigen verm.", 200, 0, "{:.0f}%")):
        v = (info or {}).get(sleutel)
        if not isinstance(v, (int, float)) or not np.isfinite(v):
            continue
        delen.append(0 if sleutel == "forwardPE" and v <= 0 else punten(v, slecht, goed))
        cijfers.append([label, fmt.format(v).replace(".", ",")])
    score = round(sum(delen) / len(delen)) if len(delen) >= 3 else None
    return score, cijfers


@functools.lru_cache(maxsize=None)
def haal_info(ticker):
    try:
        import yfinance as yf

        return yf.Ticker(ticker).info
    except Exception:
        return {}


def buitenkans(a):
    """Niveau 0-2 voor de wereld-ETF: 10% onder de jaartop en RSI(14) onder 35."""
    return int(a["onder_top"] >= 10) + int(a["rsi14"] < 35) if a else 0


def btc_signaal(df, vandaag):
    """Koerssignaal voor bitcoin, of None zonder verse data. Vuistregels, niet getest."""
    c = df["Close"].dropna()
    c = c[c.index.date < vandaag]
    if len(c) < 365 or (vandaag - c.index[-1].date()).days > 3:
        return None
    koers = c.iloc[-1]
    onder_top = (1 - koers / c.iloc[-365:].max()) * 100  # crypto handelt elke dag
    gem = c.rolling(200).mean().iloc[-1]
    r = rsi(c, 14).iloc[-1]
    if onder_top >= 40 and r < 30:
        niveau = "goud"
    elif r >= 70:
        niveau = "stop"
    elif koers < gem:
        niveau = "go"
    else:
        niveau = "wait"
    return dict(niveau=niveau, koers="€ " + f"{koers:,.0f}".replace(",", "."), datum=f"{c.index[-1]:%d-%m}",
                top=round(float(onder_top)), rsi=round(float(r)),
                gem=f"{(koers / gem - 1) * 100:+.0f}%")


def prijs(ticker, koers):
    """Koers met de munt van de beurs erbij."""
    munt = {"AS": "€", "DE": "€", "PA": "€", "MC": "€", "MI": "€",
            "SW": "CHF", "CO": "DKK", "ST": "SEK", "L": "GBp"}
    teken = munt.get(ticker.split(".")[1], "") if "." in ticker else "$"
    getal = f"{koers:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return f"{teken} {getal}"


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / down)


def analyse(df):
    """Geeft de indicatoren terug, of None bij te weinig data."""
    df = df.dropna(subset=["Close", "High", "Low"])
    if len(df) < 210:
        return None
    c, h, low = df["Close"], df["High"], df["Low"]
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
    koers, sma5 = c.iloc[-1], c.rolling(5).mean().iloc[-1]
    return dict(datum=df.index[-1].date(), koers=koers, rsi=rsi(c, 2).iloc[-1],
                sma200=c.rolling(200).mean().iloc[-1],
                naar_sma5=(sma5 / koers - 1) * 100,
                atr=tr.rolling(14).mean().iloc[-1] / koers * 100,
                jaar=(koers / c.iloc[-min(len(c), 253)] - 1) * 100,
                onder_top=(1 - koers / c.iloc[-252:].max()) * 100,
                rsi14=rsi(c, 14).iloc[-1])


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


# Woorden die alleen te weinig zeggen: dan tellen de eerste twee woorden van de naam.
ALGEMEEN = {"deutsche", "american", "general", "bank", "banco", "air", "compagnie", "advanced"}


def zoektermen(ticker, naam):
    """Regexen waarmee een kop over dit bedrijf herkend wordt."""
    woorden = [w.strip(",.") for w in (naam or "").split()]
    woorden = [w for w in woorden if w.lower() not in ("the", "koninklijke", "n.v", "")]
    termen = []
    if woorden:
        kern = " ".join(woorden[:2]) if woorden[0].lower() in ALGEMEEN else woorden[0]
        termen.append(r"(?i:\b" + re.escape(kern) + ")")
    symbool = ticker.split(".")[0]
    if len(symbool) >= 3:  # korte tickers (V, MA, BA) geven te veel valse treffers
        termen.append(r"\b" + re.escape(symbool) + r"\b")
    return termen


def over_bedrijf(titel, termen):
    return any(re.search(p, titel) for p in termen)


def kies_nieuws(items, termen, maximum=3):
    """Haalt (datum, titel, link) uit de nieuwsberichten van Yahoo."""
    uit = []
    for item in items or []:
        c = item.get("content") or {}
        url = (c.get("canonicalUrl") or {}).get("url") or ""
        if c.get("title") and url.startswith("https://") and over_bedrijf(c["title"], termen):
            uit.append(((c.get("pubDate") or "")[:10], c["title"], url))
    return sorted(uit, reverse=True)[:maximum]


def haal_nieuwsberichten(ticker):
    try:
        import yfinance as yf

        naam = haal_info(ticker).get("shortName")
        return kies_nieuws(yf.Ticker(ticker).get_news(count=30), zoektermen(ticker, naam))
    except Exception:
        return []


def waarschuwing(berichten):
    return any(w in titel.lower() for _, titel, _ in berichten for w in WAARSCHUWING)


SJABLOON = r"""<!doctype html>
<html lang="nl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="robots" content="noindex">
<meta name="theme-color" content="#0d3b45">
<title>Dagscanner</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230d3b45'/%3E%3Cpath d='M12 42l13-14 10 9 17-20' stroke='%23f2c14e' stroke-width='6' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,750&family=Instrument+Sans:wght@400;500;600&display=swap">
<style>
:root{
  --bg:#edf1f1;--surface:#fff;--sunk:#f3f6f6;--ink:#10272e;--muted:#56707a;--line:#d8e1e2;
  --deck:#0d3b45;--deck-ink:#f1f7f6;--deck-muted:#9fc0c2;--deck-line:#ffffff1f;
  --accent:#0d6672;--accent-ink:#fff;
  --go:#17845a;--wait:#b86e0c;--stop:#bd3f37;--none:#7b8f96;
  --etf:#4fc3b4;--los:#b98fe0;--btc:#f08a5d;--metaal:#f2c14e;--breed:#4fc3b4;--def:#7d9cf0;--chips:#e07fa8;--ai:#8ecf6a;
  color-scheme:light;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0a161a;--surface:#122329;--sunk:#0e1d22;--ink:#e6f0ef;--muted:#8fa9b0;--line:#22393f;
  --deck:#0f333c;--accent:#4fc3b4;--accent-ink:#06211f;
  --go:#4ecb95;--wait:#eaa844;--stop:#f07a70;--none:#7f979e;color-scheme:dark;
}}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.5 "Instrument Sans",system-ui,sans-serif;padding-bottom:calc(88px + env(safe-area-inset-bottom))}
h1,h2,h3,.num{font-family:"Bricolage Grotesque","Instrument Sans",system-ui,sans-serif;font-weight:750;line-height:1.15;margin:0;letter-spacing:-.01em}
h2{font-size:1.45rem;margin:30px 0 4px}
h3{font-size:1.13rem;font-weight:600}
p{margin:0}
.num,.row,.facts dd,.meters b,.dial b{font-variant-numeric:tabular-nums}
a{color:var(--accent);text-underline-offset:3px}
.wrap{max-width:620px;margin:0 auto;padding:0 16px}
.hint{color:var(--muted);font-size:.9rem;margin-bottom:12px}
:focus-visible{outline:3px solid var(--metaal);outline-offset:2px}

/* kop: de balans */
.deck{background:var(--deck);color:var(--deck-ink);padding:max(20px,env(safe-area-inset-top)) 0 22px;border-radius:0 0 26px 26px}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:12px}
.top h1{font-size:1.05rem;font-weight:600}
.top span{color:var(--deck-muted);font-size:.85rem;text-align:right}
.total{font-size:clamp(2.6rem,13vw,3.6rem);margin:16px 0 2px}
.sub{color:var(--deck-muted);font-size:.92rem}
.bars{display:grid;grid-template-columns:34px 1fr;gap:8px 10px;align-items:center;margin-top:18px;font-size:.82rem;color:var(--deck-muted)}
.bar{display:flex;height:16px;gap:2px;border-radius:8px;overflow:hidden;background:var(--deck-line)}
.bar i{display:block;min-width:2px;transition:flex-basis .5s ease}
.bar.goal i{opacity:.55}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin-top:12px;font-size:.8rem;color:var(--deck-muted)}
.legend span::before{content:"";display:inline-block;width:9px;height:9px;border-radius:3px;background:var(--c);margin-right:6px}
.next{margin-top:16px;padding-top:14px;border-top:1px solid var(--deck-line);font-size:.95rem}

body[data-tab=handel] #balans{display:none}
.banner{margin-top:14px;padding:12px 14px;border-radius:12px;background:var(--surface);border-left:5px solid var(--wait);font-size:.92rem}

/* kaarten */
.card{background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:16px;margin-top:12px}
.head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
.who{min-width:0}
.who h3{overflow-wrap:anywhere}
.meta{color:var(--muted);font-size:.85rem}
.light{display:inline-flex;align-items:center;gap:7px;font-weight:600;font-size:.92rem;margin-top:8px;color:var(--c)}
.light::before{content:"";width:11px;height:11px;border-radius:50%;background:currentColor;box-shadow:0 0 0 4px color-mix(in srgb,currentColor 18%,transparent)}
.go{--c:var(--go)}.wait{--c:var(--wait)}.stop{--c:var(--stop)}.none{--c:var(--none)}
.dial{flex:none;width:68px;height:68px;border-radius:50%;background:conic-gradient(var(--c) calc(var(--v)*1%),var(--line) 0);display:grid;place-items:center}
.dial b{width:54px;height:54px;border-radius:50%;background:var(--surface);display:grid;place-items:center;font:750 1.35rem "Bricolage Grotesque",system-ui,sans-serif}
.meters{display:grid;grid-template-columns:auto 1fr auto;gap:6px 10px;align-items:center;margin-top:14px;font-size:.85rem}
.meter{height:7px;border-radius:4px;background:var(--line);overflow:hidden}
.meter i{display:block;height:100%;background:var(--accent);border-radius:4px}
.facts{display:flex;flex-wrap:wrap;gap:1px;margin:14px 0 0;background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.facts div{flex:1 1 30%;background:var(--sunk);padding:8px 10px}
.facts dt{color:var(--muted);font-size:.75rem;line-height:1.3}
.facts dd{margin:2px 0 0;font-weight:600}
details{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}
summary{cursor:pointer;font-weight:600;font-size:.9rem;min-height:28px}
details ul{list-style:none;margin:6px 0 0;padding:0}
details li{padding:8px 0;font-size:.92rem;line-height:1.4}
details li small{display:block;color:var(--muted)}
button{font:600 .95rem "Instrument Sans",system-ui,sans-serif;cursor:pointer;border-radius:12px;min-height:46px;padding:0 18px;border:1px solid var(--line);background:var(--surface);color:var(--ink)}
button.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-ink)}
.card>.primary{width:100%;margin-top:14px}

/* GOUD: het enige dat glanst */
.gold{border:2px solid transparent;background:linear-gradient(var(--surface),var(--surface)) padding-box,linear-gradient(135deg,#a87908,#ffe9a3 30%,#d9a520 55%,#fff1bd 75%,#9b6f05) border-box;box-shadow:0 10px 30px -14px #c99a16}
.seal{display:inline-flex;align-items:center;gap:8px;margin-top:10px;padding:5px 14px 5px 7px;border-radius:30px;font:750 .95rem "Bricolage Grotesque",system-ui,sans-serif;color:#3d2b00;background:linear-gradient(105deg,#e7b62c 20%,#fff2bf 40%,#e7b62c 60%);background-size:250% 100%;animation:shine 1.6s ease-out 1}
.seal::before{content:"";width:18px;height:18px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#fff8d6,#e6b422 55%,#8f6600)}
@keyframes shine{from{background-position:100% 0}to{background-position:0 0}}

/* verdeling */
.rows{padding:4px 16px}
.row{display:grid;grid-template-columns:1fr auto;gap:2px 12px;padding:12px 0;border-bottom:1px solid var(--line)}
.row:last-child{border:0}
.row b{font-weight:600}
.row span{color:var(--muted);font-size:.85rem}
.row .r{text-align:right}
.cap{position:relative;grid-column:1/-1;height:8px;border-radius:4px;background:var(--line);margin-top:6px}
.cap i{position:absolute;inset:0 auto 0 0;border-radius:4px;background:var(--c)}
.cap u{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink)}

.row .mini{grid-column:1/-1;justify-self:start;min-height:38px;margin-top:10px;font-size:.85rem}

.breed{width:100%;margin-top:12px}
.tv{display:inline-flex;align-items:center;min-height:44px;margin-top:8px;color:inherit;text-decoration:underline;text-underline-offset:3px}
.card>.primary.breed{margin-top:14px}
.c.go,.c.wait,.c.stop,.c.none{color:var(--c)}
.verloop{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:10px;font-size:.85rem;color:var(--muted)}
.pos .rsi b{display:block;font-size:.9rem}
.groep{display:flex;justify-content:space-between;margin:20px 0 0}
.groep span{color:var(--muted)}
select{font:500 1.05rem "Instrument Sans",system-ui,sans-serif;color:var(--ink);background:var(--sunk);border:1px solid var(--line);border-radius:12px;min-height:46px;padding:0 10px;width:100%}
.actions.gelijk{grid-template-columns:1fr 1fr}
button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:var(--accent-ink)}
dialog{max-height:92vh;overflow-y:auto}

.grafiek select{margin-top:4px}
.grafiek label{margin-top:0}
.periodes{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:12px}
.periodes button{display:flex;flex-direction:column;align-items:center;gap:0;padding:6px 2px;min-height:48px;font-size:.8rem}
.periodes b{font-size:.9rem}
.periodes button[aria-pressed=true]{background:var(--sunk);border:2px solid var(--accent);color:var(--ink)}
.aflezen{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 10px;margin-top:16px;color:var(--muted);font-size:.85rem}
.aflezen .num{font-size:1.8rem}
.aflezen .num.go{color:var(--go)}
.aflezen .num.stop{color:var(--stop)}
#lijngrafiek{display:block;width:100%;height:auto;margin-top:8px;touch-action:pan-y;cursor:crosshair}
#lijngrafiek text{fill:var(--muted);font:10px "Instrument Sans",system-ui,sans-serif}
#lijngrafiek .raster{stroke:var(--line);stroke-width:1}
#lijngrafiek .nul{stroke:var(--muted);stroke-width:1}
#lijngrafiek .lijn{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round}
#lijngrafiek .vlak{fill:var(--accent);opacity:.12}
#lijngrafiek .punt,#kruis circle{fill:var(--accent);stroke:var(--surface);stroke-width:2}
#kruis line{stroke:var(--muted);stroke-width:1}

.thema h4{font-size:.85rem;margin:14px 0 2px;color:var(--accent)}
.thema p{overflow-wrap:break-word}

/* handel */
.rsi{flex:none;text-align:right}
.rsi .num{font-size:2.2rem;color:var(--c)}
.rsi small{display:block;color:var(--muted);font-size:.75rem}
.entry{display:flex;gap:8px;margin-top:6px}
input{font:500 1.05rem "Instrument Sans",system-ui,sans-serif;color:var(--ink);background:var(--sunk);border:1px solid var(--line);border-radius:12px;min-height:46px;padding:0 12px;width:100%;min-width:0}
label{display:block;font-size:.85rem;font-weight:600;margin-top:14px}
.entry button{flex:none;width:54px;padding:0;font-size:1.2rem}
.verdict{margin-top:8px;font-weight:600;color:var(--c);min-height:24px}

nav{position:fixed;left:0;right:0;bottom:0;background:var(--surface);border-top:1px solid var(--line);padding:8px 12px calc(8px + env(safe-area-inset-bottom));z-index:5}
nav div{max-width:600px;margin:0 auto;display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
nav button{border:0;background:none;color:var(--muted);padding-left:2px;padding-right:2px;font-size:.85rem}
nav button[aria-selected=true]{background:color-mix(in srgb,var(--accent) 15%,transparent);color:var(--ink)}
dialog{border:0;padding:20px 16px calc(20px + env(safe-area-inset-bottom));width:100%;max-width:560px;margin:auto auto 0;border-radius:24px 24px 0 0;background:var(--surface);color:var(--ink)}
dialog::backdrop{background:#04141888}
.chips{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0}
.actions{display:grid;grid-template-columns:1fr 2fr;gap:8px;margin-top:14px}
.error{color:var(--stop);font-size:.9rem;min-height:22px}
.toast{position:fixed;left:16px;right:16px;bottom:calc(84px + env(safe-area-inset-bottom));max-width:560px;margin:auto;background:var(--ink);color:var(--bg);border-radius:14px;padding:12px 16px;font-weight:600;z-index:6}
footer{color:var(--muted);font-size:.8rem;margin-top:28px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<header class="deck"><div class="wrap">
  <div class="top"><h1>Dagscanner</h1><span id="datum"></span></div>
  <div id="balans"></div>
</div></header>

<main class="wrap">
  <div id="banners"></div>

  <section id="tab-inleg" role="tabpanel">
    <h2>Je volgende inleg</h2>
    <p class="hint">De wereld-ETF brengt je het snelst in balans. Liever een aandeel? Daaronder staan er drie.</p>
    <div id="wereld"></div>
    <div id="btc"></div>
    <h2>Drie aandelen van vandaag</h2>
    <p class="hint">Stijgende trend met een terugval, uit sectoren met ruimte. De score is half instapmoment, half fundamenteel.</p>
    <div id="voorstel"></div>
  </section>

  <section id="tab-portefeuille" role="tabpanel">
    <h2>Resultaat</h2>
    <p class="hint">Tijdens beurstijd verversen de koersen ongeveer elk kwartier, met vertraging. Bitcoin is vrijwel direct. Dividend staat apart.</p>
    <div id="resultaat"></div>
    <h2>Rendement in grafiek</h2>
    <p class="hint" id="grafiek-uitleg"></p>
    <div id="grafiek"></div>
    <h2>Dividend</h2>
    <p class="hint">Bruto, vóór dividendbelasting, berekend uit de uitkering per stuk en het aantal dat je toen had. De datum is de ex-dividenddatum; het geld volgt meestal enkele weken later.</p>
    <div id="dividend"></div>
    <h2>Posities</h2>
    <p class="hint">Dag, maand en dit jaar zijn koersveranderingen in euro, ook van vóór je aankoop.</p>
    <div id="posities"></div>
    <h2>Hoofdverdeling</h2>
    <div id="verdeling"></div>
    <h2>ETF's per thema</h2>
    <p class="hint">Percentages van je ETF-deel. De streep is je doel.</p>
    <div id="themas"></div>
    <h2>Sectoren</h2>
    <p class="hint">Je hele portefeuille, gewogen naar waarde. Binnen brede ETF's wordt niet uitgesplitst.</p>
    <div id="sectoren"></div>
    <h2>Aankopen en verkopen</h2>
    <div id="log"></div>
  </section>

  <section id="tab-toekomst" role="tabpanel">
    <h2>Waar het heen gaat</h2>
    <p class="hint" id="stand"></p>
    <div id="toekomst"></div>
  </section>

  <section id="tab-handel" role="tabpanel">
    <h2>Handelskandidaten</h2>
    <p class="hint">Koop alleen binnen de instapzone. Voer je aankoop hier in, dan krijg je dezelfde dag een verkoopmelding bij de winstgrens, de verliesgrens of een halfuur voor het slot. Koersen kunnen een kwartier achterlopen. Geen advies.</p>
    <div id="handel"></div>
    <h2>Verkoopmelding</h2>
    <div id="melding"></div>
  </section>

  <footer id="voet"></footer>
</main>

<nav aria-label="Onderdelen"><div role="tablist">
  <button role="tab" data-tab="inleg">Inleg</button>
  <button role="tab" data-tab="portefeuille">Portefeuille</button>
  <button role="tab" data-tab="toekomst">Toekomst</button>
  <button role="tab" data-tab="handel">Handel</button>
</div></nav>

<input type="file" id="bestand" hidden>

<dialog id="koop">
  <form method="dialog" novalidate>
    <h3>Aankoop of verkoop</h3>
    <div class="actions gelijk"><button type="button" id="kant-koop" data-kant="koop">Gekocht</button><button type="button" id="kant-verkoop" data-kant="verkoop">Verkocht</button></div>
    <label for="fonds">Aandeel, ETF of crypto</label>
    <input id="fonds" list="fondsen" autocomplete="off" placeholder="Zoek op naam of symbool">
    <datalist id="fondsen"></datalist>
    <p class="meta" id="koop-info"></p>
    <label id="bewaakrij" hidden><input type="checkbox" id="bewaak" style="width:auto;min-height:0"> Vandaag bewaken en verkoop melden</label>
    <div id="nieuwfonds" hidden>
      <p class="banner">Dit symbool heeft nog geen live koers. Zet het in volglijst.txt op GitHub; tot dan telt je aankoopprijs.</p>
      <label for="groep">Soort</label>
      <select id="groep"><option value="5">Aandeel</option><option value="0">ETF breed gespreid</option><option value="1">ETF defensie</option><option value="2">ETF halfgeleiders</option><option value="3">ETF AI en big data</option><option value="4">ETF goud</option><option value="6">Crypto</option></select>
      <div id="sectorveld"><label for="sector">Sector</label><select id="sector"></select><input id="nieuwesector" placeholder="Naam van de sector" aria-label="Naam van de nieuwe sector" style="margin-top:8px"></div>
    </div>
    <label for="aantal">Aantal</label>
    <input id="aantal" inputmode="decimal" autocomplete="off">
    <label for="prijs">Prijs per stuk in euro</label>
    <input id="prijs" inputmode="decimal" autocomplete="off">
    <label for="kosten">Kosten in euro (mag leeg)</label>
    <input id="kosten" inputmode="decimal" autocomplete="off">
    <label for="wanneer">Datum</label>
    <input id="wanneer" type="date">
    <p class="error" id="koop-fout" role="alert"></p>
    <div class="actions"><button type="button" data-sluit>Annuleer</button><button class="primary" type="submit">Opslaan</button></div>
  </form>
</dialog>

<dialog id="bewerk">
  <form method="dialog" novalidate>
    <h3>Mijn bedragen</h3>
    <p class="meta">Alleen op dit toestel opgeslagen. Hele euro's.</p>
    <div id="velden"></div>
    <p class="error" id="bewerk-fout" role="alert"></p>
    <div class="actions"><button type="button" data-sluit>Annuleer</button><button class="primary" type="submit">Opslaan</button></div>
  </form>
</dialog>

<div class="toast" id="toast" role="status" hidden></div>

<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
'use strict';
var D = JSON.parse(document.getElementById('data').textContent);
var K = D.koersen;
// Groepen: 0-4 ETF-thema's, 5 aandelen, 6 crypto.
var POS = [['Breed gespreid', 'breed'], ['Defensie', 'def'], ['Halfgeleiders', 'chips'], ['AI en big data', 'ai'], ['Goud', 'metaal'], ['Aandelen', 'los'], ['Crypto', 'btc']];
var HOOFD = [['ETF\'s', 'etf', [0, 1, 2, 3, 4]], ['Aandelen', 'los', [5]], ['Crypto', 'btc', [6]]];
var STANDAARD = {h: [80, 15, 5], e: [75, 5, 4, 4, 12]};
var VASTE_SECTOR = ['Breed gespreid', 'Defensie', 'Technologie', 'Technologie', 'Goud', null, 'Crypto'];
var MAXIMUM = {'Technologie': 20, 'Defensie': 8, 'Financieel': 15};
var EUR = new Intl.NumberFormat('nl-NL', {style: 'currency', currency: 'EUR', maximumFractionDigits: 0});
var EUR2 = new Intl.NumberFormat('nl-NL', {style: 'currency', currency: 'EUR'});
var AANTAL = new Intl.NumberFormat('nl-NL', {maximumFractionDigits: 8});

function el(id) { return document.getElementById(id); }
function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
function som(a) { return a.reduce(function (x, y) { return x + y; }, 0); }
function getal(s) {
  // "1.234,50", "1234,5", "-2.1" en "200" worden een getal; al het andere niet.
  s = String(s).replace(/[€\s%]/g, '').replace('\u2212', '-');
  if (/^[+-]?[1-9]\d{0,2}(\.\d{3})+(,\d+)?$/.test(s)) s = s.replace(/\./g, '');
  s = s.replace(',', '.');
  return /^[+-]?(\d+(\.\d*)?|\.\d+)$/.test(s) ? Number(s) : NaN;
}
function invoer(x) { return x === null || x === undefined ? '' : String(Math.round(x * 1e8) / 1e8).replace('.', ','); }
function pct(x) { return x.toFixed(1).replace('.', ',') + '%'; }
function plus(x, f) {
  var t = f(Math.abs(x));
  if (!/[1-9]/.test(t)) return t; // geen "-0,0%"
  return (x > 0 ? '+' : '-') + t;
}
function kleur(x) { return x >= 0.05 ? 'go' : x <= -0.05 ? 'stop' : 'none'; }
function vandaag() { return new Date().toLocaleDateString('nl-NL'); }
function vandaagIso() { var x = new Date(); return x.getFullYear() + '-' + ('0' + (x.getMonth() + 1)).slice(-2) + '-' + ('0' + x.getDate()).slice(-2); }

/* opslag: blijft op dit toestel */
var st = null, oud = null, oudeLink = false;
try { st = JSON.parse(localStorage.getItem('pf2')); } catch (e) {}
try { oud = JSON.parse(localStorage.getItem('pf')); } catch (e) {}
if (st && !(st.pos && typeof st.pos === 'object' && Array.isArray(st.tx))) st = null;
function bewaar() { try { if (st) { if (!st.sinds) st.sinds = D.iso; localStorage.setItem('pf2', JSON.stringify(st)); } } catch (e) {} }
function leeg_() { return {pos: {}, tx: [], doel: oud && oud.doel}; }
function sectorVan(t, g) { return VASTE_SECTOR[g] || (K[t] && K[t].s) || 'Overig'; }
function nieuwePositie(t, q, gak) {
  var g = K[t] ? K[t].g : 5;
  return {q: q, k: gak > 0 ? q * gak : null, g: g, s: sectorVan(t, g), n: K[t] ? K[t].n : t};
}
function leesLink() {
  // #p=SYMBOOL:aantal[:gak],...
  oudeLink = /^#[vb]=/.test(location.hash);
  var m = location.hash.match(/^#p=([A-Z0-9.\-]+:[\d.]+(?::[\d.]+)?(?:,[A-Z0-9.\-]+:[\d.]+(?::[\d.]+)?)*)$/);
  if (!m || (st && st.start === m[1])) return;
  if (st && st.tx.length && !window.confirm('Deze link vervangt je posities en aankopen op dit toestel. Doorgaan?')) return;
  var nieuw = {start: m[1], pos: {}, tx: [], doel: (st || leeg_()).doel};
  m[1].split(',').forEach(function (deel) {
    var x = deel.split(':');
    if (+x[1] > 0) nieuw.pos[x[0]] = nieuwePositie(x[0], +x[1], +x[2]);
  });
  st = nieuw;
  bewaar();
}

/* rekenen */
function doelen() { return (st && st.doel) || STANDAARD; }
function prijs(t) { var p = st && st.pos[t]; return K[t] ? K[t].p : p && p.lp ? p.lp : null; }
function waarde(t) { var pr = prijs(t); return pr === null ? 0 : st.pos[t].q * pr; }
function tickers() { return st ? Object.keys(st.pos).sort(function (a, b) { return waarde(b) - waarde(a); }) : []; }
function v(g) { return som(tickers().filter(function (t) { return st.pos[t].g === g; }).map(waarde)); }
function totaal() { return som(tickers().map(waarde)); }
function sectorWaarde(s) { return som(tickers().filter(function (t) { return st.pos[t].s === s; }).map(waarde)); }
function sectorDeel(s) { var t = totaal(); return t ? 100 * sectorWaarde(s) / t : null; }
function dagWinst() {
  return som(tickers().map(function (t) { var d = K[t] && K[t].d; return d === null || d === undefined ? 0 : waarde(t) - waarde(t) / (1 + d / 100); }));
}
function resultaat() {
  var w = 0, k = 0, zonder = 0;
  tickers().forEach(function (t) {
    var p = st.pos[t];
    if (p.k === null || prijs(t) === null) zonder++; else { w += waarde(t); k += p.k; }
  });
  return {waarde: w, kosten: k, zonder: zonder, gerealiseerd: som(st.tx.map(function (r) { return r.winst || 0; }))};
}

/* bouwstenen */
function light(cls, tekst) { return '<p class="light ' + cls + '">' + esc(tekst) + '</p>'; }
function seal(t) { return '<p class="seal">' + esc(t) + '</p>'; }
function nieuws(lijst) {
  if (!lijst.length) return '<p class="meta" style="margin-top:12px">Geen kop met de bedrijfsnaam gevonden. Zoek zelf even.</p>';
  return '<details><summary>Nieuws (' + lijst.length + ')</summary><ul>' + lijst.map(function (n) {
    return '<li><a href="' + esc(n[2]) + '" target="_blank" rel="noopener">' + esc(n[1]) + '</a><small>' + esc(n[0].slice(8, 10) + '-' + n[0].slice(5, 7)) + '</small></li>';
  }).join('') + '</ul></details>';
}
function facts(f) {
  if (!f.length) return '';
  return '<dl class="facts">' + f.map(function (x) { return '<div><dt>' + esc(x[0]) + '</dt><dd' + (x[2] ? ' class="c ' + x[2] + '"' : '') + '>' + esc(x[1]) + '</dd></div>'; }).join('') + '</dl>';
}
// Yahoo-symbool naar TradingView; de link opent de grafiek in je eigen TradingView.
var TV_BEURS = {AS: 'EURONEXT', PA: 'EURONEXT', BR: 'EURONEXT', DE: 'XETR', MC: 'BME', MI: 'MIL', SW: 'SIX', CO: 'OMXCOP', ST: 'OMXSTO', L: 'LSE'};
function tvSymbool(t) {
  if (t === 'BTC-EUR') return 'COINBASE:BTCEUR';
  var i = t.lastIndexOf('.');
  if (i < 0) return t.replace('-', '.');
  var beurs = TV_BEURS[t.slice(i + 1)], kort = t.slice(0, i).replace('-', '_');
  if (!beurs) return null;
  // Londen: symbolen van twee letters krijgen bij TradingView een punt (BP. en BA.).
  return beurs + ':' + kort + (beurs === 'LSE' && kort.length === 2 ? '.' : '');
}
function tvLink(t) {
  var s = tvSymbool(t);
  return s ? '<a class="tv" href="https://www.tradingview.com/chart/?symbol=' + encodeURIComponent(s) + '" target="_blank" rel="noopener">Grafiek op TradingView</a>' : '';
}
function meter(label, w) { return '<span>' + label + '</span><span class="meter"><i style="width:' + w + '%"></i></span><b>' + w + '</b>'; }
function leeg(tekst, knop) { return '<div class="card"><p>' + tekst + '</p>' + (knop ? '<button class="primary" data-handel="">Voer je eerste aankoop in</button>' : '') + '</div>'; }

/* kop */
function balans() {
  var t = totaal();
  if (!t) {
    el('balans').innerHTML = '<p class="num total">Jouw balans</p><p class="sub">Open je persoonlijke link, of voer je aankopen in.</p><p class="next"><button class="primary" data-handel="">Voer een aankoop in</button></p>';
    return;
  }
  var doel = doelen(), dag = dagWinst(), r = resultaat();
  var deel = HOOFD.map(function (h) { return som(h[2].map(v)); });
  var balk = function (w) { return HOOFD.map(function (h, i) { return '<i style="flex:0 0 ' + w(i) + '%;background:var(--' + h[1] + ')"></i>'; }).join(''); };
  var gat = HOOFD.map(function (h, i) { return [h[0], doel.h[i] / 100 * t - deel[i]]; }).sort(function (a, b) { return b[1] - a[1]; })[0];
  var thema = [0, 1, 2, 3, 4].map(function (i) { return [POS[i][0], doel.e[i] / 100 * deel[0] - v(i)]; }).sort(function (a, b) { return b[1] - a[1]; })[0];
  el('balans').innerHTML = '<p class="num total">' + EUR.format(t) + '</p>' +
    (zonderKoers().length ? '<p class="sub">Zonder ' + esc(zonderKoers().join(', ')) + ': geen koers</p>' : '') +
    (laatstLive ? '<p class="sub">Koersen bijgewerkt ' + klok(laatstLive) + '</p>' : '') +
    '<p class="sub">' + plus(dag, EUR.format) + ' laatste handelsdag' + (r.kosten ? ' · ' + plus(r.waarde - r.kosten, EUR.format) + (r.zonder ? ' op posities met GAK' : ' sinds aankoop') : '') + '</p>' +
    '<div class="bars" role="img" aria-label="' + esc(HOOFD.map(function (h, i) { return h[0] + ' ' + pct(100 * deel[i] / t); }).join(', ')) + '"><span>Nu</span><div class="bar">' + balk(function (i) { return 100 * deel[i] / t; }) + '</div><span>Doel</span><div class="bar goal">' + balk(function (i) { return doel.h[i]; }) + '</div></div>' +
    '<p class="legend">' + HOOFD.map(function (h, i) { return '<span style="--c:var(--' + h[1] + ')">' + esc(h[0]) + ' ' + Math.round(100 * deel[i] / t) + '%</span>'; }).join('') + '</p>' +
    '<p class="next">' + (gat[1] > 1 ? 'Grootste gat: <b>' + esc(gat[0]) + '</b>, ' + EUR.format(gat[1]) + ' onder je doel.' : 'Je hoofdverdeling zit op doel.') +
    (thema[1] > 1 ? '<br>Binnen ETF\'s: <b>' + esc(thema[0]) + '</b> heeft de meeste ruimte.' : '') + '</p>';
}

/* inleg */
function koopknop(t, naam, stijl) { return '<button class="' + (stijl === undefined ? 'primary' : stijl) + ' breed" data-handel="' + esc(t) + '" data-naam="' + esc(naam) + '">Gekocht</button>'; }
function wereld() {
  var w = D.wereld;
  var teken = w.niveau === 2 ? seal('GOUD') : w.niveau === 1 ? light('wait', 'Lichte kans') : light('none', 'Gewoon inleggen');
  el('wereld').innerHTML = '<article class="card' + (w.niveau === 2 ? ' gold' : '') + '"><div class="head"><div class="who"><h3>Wereld-ETF</h3><p class="meta">VWCE, FTSE All-World</p></div>' +
    (w.koers ? '<div class="rsi"><span class="num" style="font-size:1.35rem">' + esc(w.koers) + '</span><small>slot ' + esc(w.datum) + '</small></div>' : '') + '</div>' + teken +
    (w.koers ? '<p class="meta">' + w.top + '% onder de jaartop, RSI ' + w.rsi + '</p>' : '<p class="meta">Geen actuele koers.</p>') + tvLink('VWCE.DE') + koopknop('VWCE.DE', 'Wereld-ETF') + '</article>';
}
function btc() {
  var b = D.btc, t = totaal(), doel = doelen().h[2];
  var ruimte = t ? doel / 100 * t - v(6) : null;
  var kop = '<div class="head"><div class="who"><h3>Bitcoin</h3><p class="meta">BTC in euro</p></div>' +
    (b ? '<div class="rsi"><span class="num" style="font-size:1.35rem">' + esc(b.koers) + '</span><small>slot ' + esc(b.datum) + '</small></div>' : '') + '</div>';
  if (!b) { el('btc').innerHTML = '<article class="card">' + kop + '<p class="meta">Geen actuele koers.</p>' + koopknop('BTC-EUR', 'Bitcoin', '') + '</article>'; return; }
  var tekst = {goud: 'GOUD', go: 'Gunstig: onder het 200-daags gemiddelde', wait: 'Neutraal', stop: 'Oververhit: niet najagen'}[b.niveau];
  var vol = ruimte !== null && ruimte <= 0;
  var advies = ruimte === null ? '' : vol ? light('stop', 'Niet bijkopen: crypto is ' + pct(100 * v(6) / t) + ', je doel is ' + doel + '%')
    : light('go', 'Ruimte voor ' + EUR.format(ruimte) + ' tot je doel van ' + doel + '%');
  el('btc').innerHTML = '<article class="card' + (b.niveau === 'goud' && !vol ? ' gold' : '') + '">' + kop +
    '<p class="meta" style="margin-top:12px">Koerssignaal</p>' + (b.niveau === 'goud' ? seal('GOUD') : light(b.niveau, tekst)) +
    (advies ? '<p class="meta" style="margin-top:12px">Jouw balans</p>' + advies : '') +
    facts([['Onder jaartop', b.top + '%'], ['RSI (14 dagen)', b.rsi], ['Tegenover 200 dagen', b.gem]]) + tvLink('BTC-EUR') + koopknop('BTC-EUR', 'Bitcoin', vol ? '' : 'primary') + '</article>';
}
function isGoud(k) { return k.score >= 80 && k.instap >= 75 && k.fund >= 70; }
function voorstel() {
  var t = totaal();
  var lijst = D.kandidaten.filter(function (k) {
    var d = sectorDeel(k.sector);
    return !(k.sector in MAXIMUM) || (d !== null && d < MAXIMUM[k.sector]);
  });
  // Lichtste sectoren eerst (per 2% gelijk), daarbinnen de hoogste score.
  var gewicht = function (k) { return t ? Math.floor(sectorDeel(k.sector) / 2) : 0; };
  lijst.sort(function (a, b) { return gewicht(a) - gewicht(b) || b.score - a.score; });
  var gehad = {};
  var top = lijst.filter(function (k) { if (gehad[k.sector]) return false; gehad[k.sector] = true; return true; }).slice(0, 3);
  if (!top.length) {
    el('voorstel').innerHTML = leeg(D.fundOk ? 'Vandaag geen aandeel met een goed instapmoment. Wachten is ook een keuze.' : 'Yahoo gaf vandaag geen bedrijfscijfers, dus er is geen voorstel. Draai de workflow later opnieuw.');
    return;
  }
  el('voorstel').innerHTML = top.map(function (k) {
    var cls = k.score >= 70 ? 'go' : k.score >= 55 ? 'wait' : 'stop';
    var heb = st && st.pos[k.t];
    return '<article class="card' + (isGoud(k) ? ' gold' : '') + '"><div class="head"><div class="who"><h3>' + esc(k.naam) + '</h3><p class="meta">' + esc(k.t) + ', ' + esc(k.sector.toLowerCase()) + (heb ? ', heb je al' : '') + '</p>' +
      (isGoud(k) ? seal('GOUD') : light(cls, cls === 'go' ? 'Sterk' : cls === 'wait' ? 'Redelijk' : 'Matig')) + '</div>' +
      '<div class="dial ' + cls + '" style="--v:' + k.score + '" role="img" aria-label="Totaalscore ' + k.score + ' van 100"><b>' + k.score + '</b></div></div>' +
      '<div class="meters">' + meter('Instapmoment', k.instap) + meter('Fundamenteel', k.fund) + '</div>' +
      (t ? '<p class="meta" style="margin-top:10px">' + esc(k.sector) + ' is nu ' + pct(sectorDeel(k.sector)) + ' van je portefeuille.</p>' : '') +
      facts(k.cijfers.concat([['Onder jaartop', k.top + '%'], ['RSI (14 dagen)', k.rsi], ['Slot ' + k.datum, k.koers]])) +
      nieuws(k.nieuws) + tvLink(k.t) + koopknop(k.t, k.naam) + '</article>';
  }).join('');
}

/* rendementsgrafiek */
var PERIODES = [['ytd', 'Dit jaar'], ['1d', '1 dag'], ['1m', '1 maand'], ['3m', '3 maanden'], ['6m', '6 maanden'], ['1j', '1 jaar'], ['3j', '3 jaar'], ['5j', '5 jaar'], ['alles', 'Alles']];
var MAANDEN = {'1m': 1, '3m': 3, '6m': 6, '1j': 12, '3j': 36, '5j': 60};
var periode = 'ytd', keuze = 'alles', punten = [];
try { periode = sessionStorage.getItem('periode') || periode; } catch (e) {}

function datumNL(iso) { return iso.slice(8, 10) + '-' + iso.slice(5, 7) + '-' + iso.slice(0, 4); }
function isoVan(nl) { var x = String(nl).split('-'); return x[2] + '-' + ('0' + x[1]).slice(-2) + '-' + ('0' + x[0]).slice(-2); }
function beginIndex(p) {
  var d = D.hist.d, n = d.length - 1, eind = d[n], grens;
  if (p === 'alles') return 0;
  if (p === '1d') return Math.max(0, n - 1);
  if (p === 'ytd') grens = (+eind.slice(0, 4) - 1) + '-12-31';
  else {
    var x = new Date(eind + 'T12:00:00Z'), dag = x.getUTCDate();
    x.setUTCMonth(x.getUTCMonth() - MAANDEN[p]);
    if (x.getUTCDate() !== dag) x.setUTCDate(0);
    grens = x.toISOString().slice(0, 10);
  }
  for (var i = n; i >= 0; i--) if (d[i] <= grens) return i;
  return 0;
}
function groepVan(t) {
  if (st.pos[t]) return st.pos[t].g;
  var h = st.tx.filter(function (x) { return x.t === t && x.g !== undefined; })[0];
  if (h) return h.g;
  var r = st.tx.filter(function (x) { return x.t === t && x.vorig; })[0];
  return r ? r.vorig.g : K[t] ? K[t].g : 5;
}
function selectie() {
  var alle = tickers().concat(st.tx.filter(function (r) { return !r.vast; }).map(function (r) { return r.t; }))
    .filter(function (t, i, a) { return a.indexOf(t) === i; });
  if (keuze === 'alles') return alle;
  if (keuze.indexOf('h:') === 0) return alle.filter(function (t) { return HOOFD[+keuze.slice(2)][2].indexOf(groepVan(t)) > -1; });
  return alle.filter(function (t) { return t === keuze; });
}
function aantalOp(t, datum) {
  var q = st.pos[t] ? st.pos[t].q : 0;
  st.tx.forEach(function (r) { if (r.t === t && !r.vast && isoVan(r.d) > datum) q += r.verkoop ? r.q : -r.q; });
  return q > 1e-9 ? q : 0;
}
function onbetrouwbaar() {
  // Wijkt de koershistorie ver af van wat je echt betaalde, dan klopt het symbool of de munt niet.
  var d = D.hist.d, uit = {};
  st.tx.forEach(function (r) {
    var h = D.hist.p[r.t], iso = isoVan(r.d);
    if (!r.imp || !h) return;
    for (var i = 0; i < d.length && d[i] < iso; i++) {}
    var koers = h[Math.min(i, d.length - 1)], x = koers && koers / r.p;
    if (x && (x > 1.6 || x < 0.6)) uit[r.t] = true;
  });
  return uit;
}
function reeks(p, lijst) {
  var slecht = onbetrouwbaar();
  // Tijdgewogen: bijkopen of verkopen telt niet als winst of verlies.
  var d = D.hist.d, van = beginIndex(p), factor = 1, euro = 0, uit = [], mist = {}, eerste = null;
  for (var i = van + 1; i < d.length; i++) {
    var basis = 0, winst = 0;
    lijst.forEach(function (t) {
      var h = !slecht[t] && D.hist.p[t], q0 = aantalOp(t, d[i - 1]), q1 = aantalOp(t, d[i]), in_ = 0, uit_ = 0;
      st.tx.forEach(function (r) {
        var x = r.t === t && !r.vast && isoVan(r.d);
        if (x && x > d[i - 1] && x <= d[i]) { var bedrag = r.eur || r.q * r.p; if (r.verkoop) uit_ += bedrag; else in_ += bedrag; }
      });
      if (!q0 && !q1 && !in_ && !uit_) return;
      var a = h && h[i - 1], b = h && h[i];
      if ((q0 && !a) || (q1 && !b)) { mist[t] = true; return; }
      if (q0 && q1 && t !== 'BTC-EUR' && (b / a > 5 || b / a < 0.2)) return; // duidelijke datafout
      var v0 = q0 ? q0 * a : 0, v1 = q1 ? q1 * b : 0;
      basis += v0 + in_;
      winst += v1 + uit_ - v0 - in_;
    });
    if (!basis) continue;
    if (eerste === null) { eerste = i - 1; uit.push({d: d[i - 1], r: 0, e: 0}); }
    factor *= 1 + winst / basis;
    euro += winst;
    uit.push({d: d[i], r: 100 * (factor - 1), e: euro});
  }
  // Te kort voor deze periode als de historie pas later begint.
  var kort = eerste !== null && p !== 'alles' && (eerste > van || d[van] > grensDatum(p));
  return {punten: uit, mist: Object.keys(mist), kort: kort};
}
function grensDatum(p) {
  var d = D.hist.d;
  if (p === '1d') return d[d.length - 2];
  if (p === 'ytd') return (+d[d.length - 1].slice(0, 4) - 1) + '-12-31';
  var x = new Date(d[d.length - 1] + 'T12:00:00Z');
  x.setUTCMonth(x.getUTCMonth() - MAANDEN[p]);
  return x.toISOString().slice(0, 10);
}
var B = 340, H = 200, L = 46, R = 8, T = 10, O = 24;
function xVan(i) { var a = Date.parse(punten[0].d), b = Date.parse(punten[punten.length - 1].d); return L + (B - L - R) * (Date.parse(punten[i].d) - a) / (b - a || 1); }
var yVan;
function svg() {
  var w = punten.map(function (p) { return p.r; }), lo = Math.min(0, Math.min.apply(null, w)), hi = Math.max(0, Math.max.apply(null, w));
  if (hi - lo < 1) { hi += 0.5; lo -= 0.5; }
  var ruw = (hi - lo) / 4, macht = Math.pow(10, Math.floor(Math.log(ruw) / Math.LN10)), stap = [1, 2, 2.5, 5, 10].map(function (m) { return m * macht; }).filter(function (s) { return s >= ruw; })[0];
  lo = Math.floor(lo / stap) * stap; hi = Math.ceil(hi / stap) * stap;
  yVan = function (r) { return T + (H - T - O) * (hi - r) / (hi - lo); };
  var uit = '', n = punten.length - 1;
  for (var k = lo; k <= hi + stap / 2; k += stap) {
    var y = yVan(k).toFixed(1), nul = Math.abs(k) < stap / 2;
    uit += '<line class="' + (nul ? 'nul' : 'raster') + '" x1="' + L + '" x2="' + (B - R) + '" y1="' + y + '" y2="' + y + '"/><text x="' + (L - 6) + '" y="' + (+y + 3.5) + '" text-anchor="end">' + (nul ? '0' : plus(+k.toFixed(2), function (z) { return String(z).replace('.', ','); })) + '%</text>';
  }
  var lijn = punten.map(function (p, i) { return (i ? 'L' : 'M') + xVan(i).toFixed(1) + ' ' + yVan(p.r).toFixed(1); }).join('');
  uit += '<path class="vlak" d="' + lijn + 'L' + xVan(n).toFixed(1) + ' ' + yVan(0).toFixed(1) + 'L' + L + ' ' + yVan(0).toFixed(1) + 'Z"/><path class="lijn" d="' + lijn + '"/>' +
    '<circle class="punt" cx="' + xVan(n).toFixed(1) + '" cy="' + yVan(punten[n].r).toFixed(1) + '" r="4"/>' +
    '<g id="kruis" style="display:none"><line y1="' + T + '" y2="' + (H - O) + '"/><circle r="4.5"/></g>' +
    '<text x="' + L + '" y="' + (H - 6) + '">' + datumNL(punten[0].d) + '</text><text x="' + (B - R) + '" y="' + (H - 6) + '" text-anchor="end">' + datumNL(punten[n].d) + '</text>';
  return '<svg id="lijngrafiek" viewBox="0 0 ' + B + ' ' + H + '" tabindex="0" role="img" aria-label="Rendement van ' + datumNL(punten[0].d) + ' tot ' + datumNL(punten[n].d) + ': ' + plus(punten[n].r, pct) + '. Gebruik de pijltjes om per datum te lezen.">' + uit + '</svg>';
}
var cursor = null;
function lees(i) {
  var p = punten[i === null ? punten.length - 1 : i], g = el('kruis');
  el('aflezen').innerHTML = '<span class="num c ' + kleur(p.r) + '">' + plus(p.r, pct) + '</span><span>' + plus(p.e, EUR.format) + (i === null ? ' van ' + datumNL(punten[0].d) + ' tot ' : ' tot en met ') + datumNL(p.d) + '</span>';
  g.style.display = i === null ? 'none' : '';
  if (i === null) return;
  var x = xVan(i), l = g.firstChild, c = g.lastChild;
  l.setAttribute('x1', x); l.setAttribute('x2', x); c.setAttribute('cx', x); c.setAttribute('cy', yVan(p.r));
}
function grafiek() {
  var vak = el('grafiek');
  el('grafiek-uitleg').textContent = st && st.imp ? 'Je werkelijke koersrendement, met aankoopdatums en kosten uit DEGIRO. Bijkopen telt niet als winst. Dividend telt niet mee.'
    : 'Koersrendement van wat je nu bezit, zonder dividend. Importeer je DEGIRO-bestand voor je werkelijke rendement.';
  if (!st || (!tickers().length && !st.tx.length) || !D.hist || D.hist.d.length < 2) { vak.innerHTML = leeg('Nog geen grafiek: daarvoor zijn posities en koershistorie nodig.'); return; }
  var opties = '<option value="alles">Hele portefeuille</option>' + HOOFD.map(function (h, i) {
    return tickers().some(function (t) { return h[2].indexOf(st.pos[t].g) > -1; }) ? '<option value="h:' + i + '">' + h[0] + '</option>' : '';
  }).join('') + tickers().map(function (t) { return '<option value="' + esc(t) + '">' + esc(st.pos[t].n) + '</option>'; }).join('');
  if (keuze !== 'alles' && keuze.indexOf('h:') !== 0 && !st.pos[keuze]) keuze = 'alles';
  var lijst = selectie();
  var alles = {};
  // Zonder aankoopdatums geen lange periodes voor een mandje: oude, omgerekende koersen
  // (zoals na een reverse split) zouden met de huidige aantallen alles overheersen.
  var mandje = keuze === 'alles' || keuze.indexOf('h:') === 0;
  PERIODES.forEach(function (p) {
    var lang = !st.imp && mandje && ['3j', '5j', 'alles'].indexOf(p[0]) > -1;
    alles[p[0]] = lang ? {punten: [], mist: [], kort: false, geblokkeerd: true} : reeks(p[0], lijst);
  });
  var nu = alles[periode] || alles.ytd;
  punten = nu.punten;
  cursor = null;
  var noten = [];
  if (nu.kort && punten.length) noten.push('Gegevens beginnen pas op ' + datumNL(punten[0].d) + '.');
  if (nu.mist.length && punten.length) noten.push('Niet of niet overal meegerekend: ' + nu.mist.map(function (t) { var r = st.tx.filter(function (x) { return x.t === t; })[0]; return st.pos[t] ? st.pos[t].n : r ? r.n : t; }).join(', ') + ' (geen of onbetrouwbare koers).');
  if (periode === 'alles') noten.push(st.imp ? 'Alles loopt vanaf je eerste aankoop.' : 'Alles gaat maximaal 10 jaar terug.');
  vak.innerHTML = '<div class="card grafiek"><label for="keuze">Toon</label><select id="keuze">' + opties + '</select>' +
    '<div class="periodes" role="group" aria-label="Periode">' + PERIODES.map(function (p) {
      var x = alles[p[0]], laatste = x.punten.length && !x.kort ? x.punten[x.punten.length - 1].r : null;
      return '<button type="button" data-periode="' + p[0] + '" aria-pressed="' + (p[0] === periode) + '"><span>' + p[1] + '</span><b class="c ' + (laatste === null ? 'none' : kleur(laatste)) + '">' + (laatste === null ? 'n.v.t.' : plus(laatste, pct)) + '</b></button>';
    }).join('') + '</div>' +
    (punten.length > 1 ? '<p id="aflezen" class="aflezen" aria-live="polite"></p>' + svg() : '<p class="meta" style="margin-top:12px">' + (nu.geblokkeerd ? '3 jaar, 5 jaar en Alles kunnen pas als de app je aankoopdatums kent.' : 'Voor deze keuze is nog geen koershistorie.') + '</p>') +
    (st.imp ? '' : '<p class="banner" style="margin-top:12px">Je DEGIRO-bestand staat nog niet in de app. Dit is daarom niet je eigen rendement, maar de koersontwikkeling van wat je nu bezit.</p><button type="button" class="primary breed" data-import>Importeer DEGIRO-bestand</button>') +
    noten.map(function (n) { return '<p class="meta">' + esc(n) + '</p>'; }).join('') + '</div>';
  el('keuze').value = keuze;
  if (punten.length > 1) lees(null);
}
function dichtsteBij(ev) {
  var r = el('lijngrafiek').getBoundingClientRect(), x = (ev.clientX - r.left) * B / r.width, beste = 0, afstand = Infinity;
  for (var i = 0; i < punten.length; i++) { var a = Math.abs(xVan(i) - x); if (a < afstand) { afstand = a; beste = i; } }
  return beste;
}
['pointerdown', 'pointermove'].forEach(function (soort) {
  document.addEventListener(soort, function (ev) { if (ev.target.closest && ev.target.closest('#lijngrafiek')) { cursor = dichtsteBij(ev); lees(cursor); } });
});
document.addEventListener('pointerout', function (ev) {
  if (ev.pointerType === 'mouse' && ev.target.closest && ev.target.closest('#lijngrafiek') && !(ev.relatedTarget && ev.relatedTarget.closest && ev.relatedTarget.closest('#lijngrafiek'))) { cursor = null; lees(null); }
});
document.addEventListener('keydown', function (ev) {
  if (ev.target.id !== 'lijngrafiek' || (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight')) return;
  ev.preventDefault();
  cursor = Math.max(0, Math.min(punten.length - 1, (cursor === null ? punten.length - 1 : cursor) + (ev.key === 'ArrowLeft' ? -1 : 1)));
  lees(cursor);
});

/* dividend */
function dividendRegels() {
  // Zonder DEGIRO-bestand zijn oude aankoopdatums onbekend: dan telt alleen vanaf de eerste opslag.
  var vanaf = st.imp ? '' : st.sinds || D.iso, uit = [];
  var alle = tickers().concat(st.tx.map(function (r) { return r.t; })).filter(function (t, i, a) { return a.indexOf(t) === i; });
  alle.forEach(function (t) {
    (D.dividend[t] || []).forEach(function (x) {
      if (x[0] <= vanaf) return;
      var dag = new Date(x[0] + 'T12:00:00Z');
      dag.setUTCDate(dag.getUTCDate() - 1);
      var q = aantalOp(t, dag.toISOString().slice(0, 10)); // wie de dag ervoor had, krijgt het
      if (q) uit.push({t: t, d: x[0], q: q, dps: x[1], e: q * x[1]});
    });
  });
  return uit.sort(function (a, b) { return b.d.localeCompare(a.d); });
}
function naamVan(t) { var r = st.tx.filter(function (x) { return x.t === t; })[0]; return st.pos[t] ? st.pos[t].n : K[t] ? K[t].n : r ? r.n : t; }
function eenJaarTerug() { return (+D.iso.slice(0, 4) - 1) + D.iso.slice(4); }
function dividendTotaal() { return st && D.dividend ? som(dividendRegels().map(function (r) { return r.e; })) : 0; }
function dividend() {
  var vak = el('dividend');
  if (!st || (!tickers().length && !st.tx.length)) { vak.innerHTML = leeg('Nog geen posities.'); return; }
  var regels = dividendRegels(), grens = eenJaarTerug();
  var verwacht = tickers().map(function (t) {
    return {t: t, e: st.pos[t].q * som((D.dividend[t] || []).filter(function (x) { return x[0] > grens; }).map(function (x) { return x[1]; }))};
  }).filter(function (r) { return r.e > 0; }).sort(function (a, b) { return b.e - a.e; });
  var jaarbedrag = som(verwacht.map(function (r) { return r.e; })), jaren = {}, per = {};
  regels.forEach(function (r) { var j = r.d.slice(0, 4); jaren[j] = (jaren[j] || 0) + r.e; per[r.t] = (per[r.t] || 0) + r.e; });
  var f = [['Opgebouwd', EUR2.format(dividendTotaal())], ['Dit jaar', EUR2.format(jaren[D.iso.slice(0, 4)] || 0)], ['Verwacht per jaar', EUR2.format(jaarbedrag)]];
  if (totaal()) f.push(['Van je waarde', pct(100 * jaarbedrag / totaal())]);
  var hoogste = Math.max.apply(null, [1].concat(Object.keys(jaren).map(function (j) { return jaren[j]; })));
  var balk = function (naam, bedrag, max, extra) {
    return '<div class="row"><b>' + esc(naam) + '</b><b class="r">' + EUR2.format(bedrag) + '</b>' + (extra ? '<span>' + esc(extra) + '</span><span></span>' : '') +
      '<div class="cap" style="--c:var(--accent)"><i style="width:' + (100 * bedrag / max) + '%"></i></div></div>';
  };
  // Zonder DEGIRO-bestand geen rij nullen tonen, maar zeggen wat er nodig is.
  if (!st.imp && !regels.length) {
    vak.innerHTML = '<div class="card"><p class="banner">Je transactiebestand staat nog niet in de app op dit toestel. Daardoor weet de app niet wanneer je kocht en kan hij je opgebouwde dividend niet berekenen.</p>' +
      facts([['Verwacht per jaar', EUR2.format(jaarbedrag)]]) + '<button class="primary breed" data-import>Importeer DEGIRO-bestand</button></div>' +
      (verwacht.length ? '<div class="card rows">' + verwacht.map(function (r) { return '<div class="row"><b>' + esc(naamVan(r.t)) + '</b><b class="r">' + EUR2.format(r.e) + ' per jaar</b></div>'; }).join('') + '</div>' : '');
    return;
  }
  var namen = Object.keys(per).concat(verwacht.map(function (r) { return r.t; })).filter(function (t, i, a) { return a.indexOf(t) === i; })
    .sort(function (a, b) { return (per[b] || 0) - (per[a] || 0); });
  var lijst = function (titel, inhoud) { return '<details class="card"><summary>' + titel + '</summary><div class="rows">' + inhoud + '</div></details>'; };
  vak.innerHTML = '<div class="card">' + facts(f) +
    '<p class="meta" style="margin-top:10px">' + (st.imp ? 'Opgebouwd sinds je eerste aankoop.' : 'Zonder DEGIRO-bestand telt de app pas vanaf ' + datumNL(st.sinds || D.iso) + '. Importeer het bestand voor je hele historie.') +
    ' "Verwacht per jaar" is wat je huidige aantallen in de afgelopen 12 maanden zouden hebben opgeleverd; een garantie is het niet.</p></div>' +
    (Object.keys(jaren).length ? '<div class="card rows">' + Object.keys(jaren).sort().reverse().map(function (j) { return balk(j, jaren[j], hoogste); }).join('') + '</div>' : '') +
    (namen.length ? lijst('Per aandeel en ETF', namen.map(function (t) {
      var v = verwacht.filter(function (r) { return r.t === t; })[0];
      return '<div class="row"><b>' + esc(naamVan(t)) + '</b><b class="r">' + EUR2.format(per[t] || 0) + '</b><span>opgebouwd' + (st.pos[t] ? '' : ', verkocht') + '</span><span class="r">' + (v ? EUR2.format(v.e) + ' per jaar' : '') + '</span></div>';
    }).join('')) : '') +
    (regels.length ? lijst('Laatste uitkeringen', regels.slice(0, 12).map(function (r) {
      return '<div class="row"><b>' + esc(naamVan(r.t)) + '</b><b class="r">' + EUR2.format(r.e) + '</b><span>' + datumNL(r.d) + '</span><span class="r">' + AANTAL.format(r.q) + ' × ' + String(r.dps).replace('.', ',') + '</span></div>';
    }).join('')) : '');
}

/* portefeuille */
function zonderKoers() { return tickers().filter(function (t) { return prijs(t) === null; }); }
function resultaatKaart() {
  if (!tickers().length) { el('resultaat').innerHTML = leeg('Nog geen posities.', true) + '<button class="breed" data-import>Importeer DEGIRO-bestand</button>'; return; }
  var r = resultaat(), winst = r.waarde - r.kosten, dag = dagWinst();
  var f = [['Waarde', EUR.format(totaal())], ['Laatste handelsdag', plus(dag, EUR.format), kleur(dag)]];
  if (r.kosten) f.push(['Ingelegd', EUR.format(r.kosten)], ['Koerswinst', plus(winst, EUR.format), kleur(winst)], ['Rendement', plus(100 * winst / r.kosten, pct), kleur(winst)]);
  if (r.gerealiseerd) f.push(['Verkocht, resultaat', plus(r.gerealiseerd, EUR.format), kleur(r.gerealiseerd)]);
  var mist = zonderKoers();
  el('resultaat').innerHTML = (mist.length ? '<p class="banner">Geen koers voor ' + esc(mist.join(', ')) + '. Deze tellen niet mee in je totaal.</p>' : '') + '<div class="card">' + facts(f) +
    (r.zonder ? '<p class="meta" style="margin-top:10px">' + r.zonder + (r.zonder === 1 ? ' positie telt' : ' posities tellen') + ' niet mee in het rendement: vul bij Details de gemiddelde aankoopkoers (GAK) in.</p>' : '') +
    (r.gerealiseerd && r.kosten ? '<p class="meta" style="margin-top:10px">Totaal resultaat met verkopen: ' + plus(winst + r.gerealiseerd, EUR.format) + '</p>' : '') +
    (dividendTotaal() ? '<p class="meta" style="margin-top:10px">Inclusief ' + EUR.format(dividendTotaal()) + ' bruto dividend' + (r.kosten ? ': ' + plus(winst + r.gerealiseerd + dividendTotaal(), EUR.format) + ' totaal' : '') + '.</p>' : '') +
    (st.imp ? '<p class="meta" style="margin-top:10px">DEGIRO-bestand tot en met ' + datumNL(st.imp) + '.</p>' : '') +
    '<button class="primary breed" data-handel="">Aankoop of verkoop</button><button class="breed" data-import>Importeer DEGIRO-bestand</button><button class="breed" data-kopie style="margin-top:8px">Kopieer mijn link (reservekopie)</button></div>';
}
function positie(t) {
  var p = st.pos[t], k = K[t], w = waarde(t), pr = prijs(t), winst = p.k === null || pr === null ? null : w - p.k;
  var f = D.fund[t];
  var verloop = k ? [['Dag', k.d], ['Maand', k.m], ['Dit jaar', k.j]].filter(function (x) { return x[1] !== null; }).map(function (x) {
    return '<span>' + x[0] + ' <b class="c ' + kleur(x[1]) + '">' + plus(x[1], pct) + '</b></span>';
  }).join('') + (k.tijd ? '<span>koers ' + klok(k.tijd) + '</span>' : '') : '<span>Geen koers voor dit symbool.</span>';
  var feiten = [['GAK', p.k === null ? 'Onbekend' : EUR2.format(p.k / p.q)], ['Ingelegd', p.k === null ? 'Onbekend' : EUR.format(p.k)], ['Deel van totaal', pct(100 * w / totaal())], ['Sector', p.s]];
  return '<article class="card pos"><div class="head"><div class="who"><h3>' + esc(p.n) + '</h3><p class="meta">' + AANTAL.format(p.q) + ' × ' + (pr === null ? 'onbekend' : EUR2.format(pr)) + '</p></div>' +
    '<div class="rsi"><span class="num" style="font-size:1.25rem">' + EUR.format(w) + '</span>' +
    (winst === null ? '<small>GAK ontbreekt</small>' : '<b class="c ' + kleur(winst) + '">' + plus(winst, EUR.format) + (p.k ? ' (' + plus(100 * winst / p.k, pct) + ')' : '') + '</b>') + '</div></div>' +
    '<p class="verloop">' + verloop + '</p>' +
    '<details data-open="' + esc(t) + '"><summary>Details</summary>' + facts(feiten) +
    (f && f.score !== null ? '<p class="meta" style="margin-top:12px">Fundamenteel ' + f.score + ' van 100</p>' + facts(f.cijfers) : '') + tvLink(t) +
    '<div class="actions gelijk"><button data-handel="' + esc(t) + '">Koop of verkoop</button>' + (st.tx.some(function (r) { return r.imp && r.t === t; }) ? '' : '<button data-wijzig="' + esc(t) + '">Aanpassen</button>') + '</div></details></article>';
}
function posities() {
  var open = {};
  document.querySelectorAll('details[data-open][open]').forEach(function (d) { open[d.dataset.open] = true; });
  el('posities').innerHTML = HOOFD.map(function (h) {
    var lijst = tickers().filter(function (t) { return h[2].indexOf(st.pos[t].g) > -1; });
    return lijst.length ? '<h3 class="groep">' + h[0] + ' <span>' + EUR.format(som(lijst.map(waarde))) + '</span></h3>' + lijst.map(positie).join('') : '';
  }).join('');
  document.querySelectorAll('details[data-open]').forEach(function (d) { if (open[d.dataset.open]) d.open = true; });
}
function rij(naam, w, basis, doel, kl) {
  var nu = basis ? 100 * w / basis : 0, gat = doel / 100 * basis - w;
  return '<div class="row"><b>' + esc(naam) + '</b><b class="r">' + EUR.format(w) + '</b><span>' + pct(nu) + ', doel ' + doel + '%</span><span class="r">' +
    (Math.abs(gat) < basis * .01 ? 'op doel' : EUR.format(Math.abs(gat)) + (gat > 0 ? ' te weinig' : ' te veel')) + '</span>' +
    '<div class="cap" style="--c:var(--' + kl + ')"><i style="width:' + Math.min(100, nu) + '%"></i><u style="left:' + Math.min(100, doel) + '%"></u></div></div>';
}
function verdeling() {
  var t = totaal();
  if (!t) { el('verdeling').innerHTML = el('themas').innerHTML = el('sectoren').innerHTML = ''; return; }
  var doel = doelen(), etf = som([0, 1, 2, 3, 4].map(v));
  el('verdeling').innerHTML = '<div class="card rows">' + HOOFD.map(function (h, i) { return rij(h[0], som(h[2].map(v)), t, doel.h[i], h[1]); }).join('') + '</div><button class="breed" data-doelen>Doelen aanpassen</button>';
  el('themas').innerHTML = '<div class="card rows">' + [0, 1, 2, 3, 4].map(function (i) { return rij(POS[i][0], v(i), etf, doel.e[i], POS[i][1]); }).join('') + '</div>';
  // Elke sector die je bezit, gewogen naar waarde. Nieuwe sectoren verschijnen vanzelf.
  var namen = tickers().map(function (x) { return st.pos[x].s; }).filter(function (s, i, a) { return a.indexOf(s) === i; })
    .sort(function (a, b) { return sectorWaarde(b) - sectorWaarde(a); });
  el('sectoren').innerHTML = '<div class="card rows">' + namen.map(function (s) {
    var d = sectorDeel(s), max = MAXIMUM[s], vol = max && d >= max;
    return '<div class="row"><b>' + esc(s) + '</b><b class="r">' + pct(d) + '</b><span>' + EUR.format(sectorWaarde(s)) + '</span><span class="r">' + (max ? 'maximum ' + max + '%' + (vol ? ', vol' : '') : '') + '</span>' +
      '<div class="cap" style="--c:var(--' + (vol ? 'stop' : 'accent') + ')"><i style="width:' + Math.min(100, d) + '%"></i>' + (max ? '<u style="left:' + max + '%"></u>' : '') + '</div></div>';
  }).join('') + '</div>';
}
function logboek() {
  if (!st || !st.tx.length) { el('log').innerHTML = leeg('Nog geen aankopen ingevoerd.'); return; }
  var laatste = {};
  st.tx.forEach(function (r, i) { laatste[r.t] = i; });
  el('log').innerHTML = '<details class="card"><summary>Alle ' + st.tx.length + ' transacties</summary><div class="rows">' + st.tx.map(function (r, i) {
    return '<div class="row"><b>' + (r.verkoop ? 'Verkocht ' : 'Gekocht ') + esc(r.n) + '</b><b class="r">' + EUR2.format(r.q * r.p) + '</b><span>' + AANTAL.format(r.q) + ' × ' + EUR2.format(r.p) + ', ' + esc(r.d) + '</span><span class="r">' +
      (laatste[r.t] === i && !r.vast && !r.imp ? '<button class="mini" data-wis="' + i + '">Wis</button>' : '') + '</span></div>';
  }).reverse().join('') + '</div></details>';
}

/* toekomst */
function toekomst() {
  var leeftijd = D.stand ? (Date.parse(D.iso) - Date.parse(isoVan(D.stand))) / 864e5 : 99;
  el('stand').textContent = 'Vijf kleinere beursbedrijven bij ontwikkelingen die eraan komen. Geen advies. Analyse van ' + (D.stand || 'onbekend') + ', wekelijks bijgewerkt door Claude.' +
    (leeftijd > 10 ? ' Let op: de laatste update is ouder dan 10 dagen.' : '') + (D.wijzigingen ? ' Laatste wijziging: ' + D.wijzigingen : '');
  el('toekomst').innerHTML = D.toekomst.map(function (k) {
    var h = D.hist.p[k.t], n = D.hist.d.length - 1, jaar = null, x = K[k.t];
    if (h && n > 0) { var i = beginIndex('1j'); if (h[i] && h[n]) jaar = 100 * (h[n] / h[i] - 1); }
    var f = [];
    if (x) f.push(['Koers', EUR2.format(x.p)]);
    if (jaar !== null) f.push(['1 jaar', plus(jaar, pct), kleur(jaar)]);
    if (k.waarde) f.push(['Beurswaarde', '€ ' + String(k.waarde).replace('.', ',') + ' mld']);
    var deel = function (kop, tekst) { return '<h4>' + kop + '</h4><p>' + esc(tekst) + '</p>'; };
    return '<article class="card thema"><h3>' + esc(k.thema) + '</h3><p class="meta">' + esc((x ? x.n : k.zoek) + ', ' + k.beurs) + (st && st.pos[k.t] ? ', heb je al' : '') + '</p>' +
      deel('Wat komt eraan', k.komt) + deel('De rol van dit bedrijf', k.rol) +
      '<h4>Vraag door technologie: ' + esc(k.vraag) + '</h4><p>' + esc(k.waarom) + '</p>' + deel('Om te volgen', k.volg) + deel('Wat kan misgaan', k.risico) +
      facts(f) + '<details><summary>Bronnen</summary><ul>' + k.bron.map(function (b) { return '<li><a href="' + esc(b[1]) + '" target="_blank" rel="noopener">' + esc(b[0]) + '</a></li>'; }).join('') + '</ul></details>' +
      nieuws(k.nieuws) + tvLink(k.t) + koopknop(k.t, x ? x.n : k.zoek, '') + '</article>';
  }).join('');
}

/* handel */
function handel() {
  if (!D.handel.length) { el('handel').innerHTML = leeg('Vandaag geen kandidaten. Niets doen is prima.'); return; }
  el('handel').innerHTML = D.handel.map(function (k, i) {
    var signaal = k.rsi < 10, goud = k.rsi < 5 && !k.alarm;
    var cls = !signaal ? 'none' : k.alarm ? 'wait' : 'go';
    return '<article class="card' + (goud ? ' gold' : '') + '"><div class="head"><div class="who"><h3>' + esc(k.naam) + '</h3><p class="meta">' + esc(k.t) + '</p>' +
      (goud ? seal('GOUD') : light(cls, !signaal ? 'Geen signaal, niet kopen' : k.alarm ? 'Eerst nieuws lezen' : 'Kandidaat')) + '</div>' +
      '<div class="rsi ' + cls + '"><span class="num">' + (k.rsi < 1 ? '&lt;1' : Math.round(k.rsi)) + '</span><small>RSI 2 dagen</small></div></div>' +
      facts([['Slot ' + k.datum, k.koers], ['Tot 5-daags gem.', k.sma], ['Dagbeweging (ATR)', k.atrT], ['Kwartaalcijfers', k.cijfers]]) +
      (signaal ? '<label for="dag' + i + '">Verandering bij opening (%)</label><div class="entry"><button type="button" data-teken="dag' + i + '" aria-label="Wissel plus en min">±</button><input id="dag' + i + '" data-zone="' + i + '" inputmode="decimal" autocomplete="off" placeholder="uit DEGIRO, bv. -0,8"></div><p class="verdict" aria-live="polite"></p>' : '') +
      nieuws(k.nieuws) + tvLink(k.t) + (signaal ? '<button class="primary breed" data-handel="' + esc(k.t) + '" data-naam="' + esc(k.naam) + '" data-dag="1">Gekocht, bewaak vandaag</button>' : '') + '</article>';
  }).join('');
}
/* verkoopmelding: je aankoop gaat alleen naar je eigen geheime ntfy-kanaal, zonder aantal */
var kanaal = null;
try { kanaal = localStorage.getItem('ntfy'); } catch (e) {}
function meldingKaart() {
  el('melding').innerHTML = '<div class="card">' + (kanaal
    ? '<p>Je geheime kanaal:</p><p style="overflow-wrap:anywhere"><b>' + esc(kanaal) + '</b></p><p class="meta">Abonneer je hierop in de app ntfy en zet het op GitHub als secret NTFY_TOPIC. Deel het met niemand.</p><button class="breed" data-ntfy="kopieer">Kopieer kanaal</button><button class="breed" data-ntfy="test">Stuur testmelding</button>'
    : '<p>Nog niet ingesteld. De app maakt een geheim kanaal voor je meldingen.</p><button class="primary breed" data-ntfy="maak">Maak kanaal</button>') + '</div>';
}
function naarNtfy(doel, tekst) {
  var post = function (pad, body) {
    return fetch('https://ntfy.sh/' + pad, {method: 'POST', body: body}).then(function (r) {
      if (!r.ok) throw new Error(r.status === 429 ? 'te veel berichten, probeer later (429)' : 'foutcode ' + r.status + ' van ntfy');
    }, function () { throw new Error(navigator.onLine === false ? 'geen internet' : 'geen verbinding met ntfy.sh, mogelijk geblokkeerd'); });
  };
  // Lukt het gewone adres niet, dan nog eens via het hoofdadres.
  return post(doel, tekst).catch(function () { return post('', JSON.stringify({topic: doel, message: tekst})); });
}
function bewaakBericht(wat, t, p, n) {
  naarNtfy(kanaal + '-in', JSON.stringify({wat: wat, t: t, p: p, n: n}))
    .then(function () { toast(wat === 'koop' ? 'Bewaking aangevraagd: ' + n : 'Bewaking gestopt: ' + n); })
    .catch(function (e) { toast('Let op: bewaking niet bijgewerkt voor ' + n + ': ' + e.message); });
}
el('melding').addEventListener('click', function (ev) {
  var b = ev.target.closest('[data-ntfy]');
  if (!b) return;
  if (b.dataset.ntfy === 'maak') {
    var a = new Uint8Array(16);
    crypto.getRandomValues(a);
    kanaal = 'dagscanner-' + Array.from(a, function (x) { return ('0' + x.toString(16)).slice(-2); }).join('');
    try { localStorage.setItem('ntfy', kanaal); } catch (e) {}
    meldingKaart();
  } else if (b.dataset.ntfy === 'kopieer') {
    navigator.clipboard.writeText(kanaal).then(function () { toast('Gekopieerd'); }, function () { toast('Kopiëren lukt niet, selecteer de tekst'); });
  } else naarNtfy(kanaal, 'Testmelding van Dagscanner').then(function () { toast('Testmelding verstuurd'); }, function (e) { toast('Mislukt: ' + e.message); });
});
meldingKaart();
function zone(input) {
  var k = D.handel[input.dataset.zone], x = getal(input.value), o = input.parentNode.nextElementSibling, r;
  if (isNaN(x)) r = ['none', ''];
  else if (x > k.smaP) r = ['stop', 'Signaal weg: boven het 5-daags gemiddelde'];
  else if (x > 0.5) r = ['wait', 'Niet najagen'];
  else if (x >= -k.atr) r = ['go', 'Binnen de instapzone'];
  else r = ['stop', 'Forse daling: eerst nieuws lezen'];
  o.className = 'verdict ' + r[0];
  o.textContent = r[1];
}

/* actuele koersen: live.json (elk kwartier, vertraagd) en Bitcoin rechtstreeks */
var LIVE = 'https://raw.githubusercontent.com/Charlesjacques85/dagscanner/live/live.json';
var BTC_LIVE = 'https://api.coinbase.com/v2/prices/BTC-EUR/spot';
var SLOT = JSON.parse(JSON.stringify(K)), laatstLive = null;
function klok(tijd) {
  var x = new Date(tijd), t = x.toLocaleTimeString('nl-NL', {hour: '2-digit', minute: '2-digit'});
  return x.toDateString() === new Date().toDateString() ? t : ('0' + x.getDate()).slice(-2) + '-' + ('0' + (x.getMonth() + 1)).slice(-2) + ' ' + t;
}
function neem(t, p, vorig, tijd) {
  var s = SLOT[t];
  if (!s || !(p > 0) || tijd.slice(0, 10) < s.dat) return false;
  if (t !== 'BTC-EUR' && (p / s.p > 1.6 || p / s.p < 0.6)) return false; // duidelijke datafout
  var f = p / s.p, mee = function (x) { return x === null ? null : 100 * ((1 + x / 100) * f - 1); };
  K[t].p = p;
  K[t].d = vorig > 0 ? 100 * (p / vorig - 1) : mee(s.d);
  K[t].m = mee(s.m);
  K[t].j = mee(s.j);
  K[t].tijd = tijd;
  if (!laatstLive || Date.parse(tijd) > Date.parse(laatstLive)) laatstLive = tijd;
  return true;
}
function verversWeergave() {
  balans(); resultaatKaart(); posities(); verdeling();
  handelLive();
}
function handelLive() {
  D.handel.forEach(function (k, i) {
    var x = K[k.t], veld = el('dag' + i);
    if (!x || !x.tijd || !veld || new Date(x.tijd).toDateString() !== new Date().toDateString()) return;
    if (veld.value && veld.dataset.vanzelf !== veld.value) return; // zelf ingevuld: niet overschrijven
    veld.value = veld.dataset.vanzelf = x.d.toFixed(1).replace('.', ',');
    zone(veld);
    var uitleg = veld.parentNode.previousElementSibling;
    uitleg.textContent = 'Verandering sinds gisteren (%), koers van ' + klok(x.tijd);
  });
}
function haal(url) { return fetch(url, {cache: 'no-store'}).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }); }
function haalLive() {
  haal(LIVE + '?t=' + Math.floor(Date.now() / 60000)).then(function (d) {
    var raak = false;
    Object.keys(d.k).forEach(function (t) { var q = d.k[t]; if (neem(t, q.p, q.vorig, q.tijd)) raak = true; });
    if (raak) verversWeergave();
  }).catch(function () {}); // geen live koersen: de slotkoersen blijven staan
}
function haalBtc() {
  haal(BTC_LIVE).then(function (d) {
    var nu = new Date().toISOString(), s = SLOT['BTC-EUR'];
    if (s && neem('BTC-EUR', Number(d.data.amount), s.p, nu)) verversWeergave();
  }).catch(function () {});
}
var rondes = 0;
function ververs() {
  if (document.hidden) return;
  haalBtc();
  if (rondes++ % 5 === 0) haalLive();
}
document.addEventListener('visibilitychange', function () { if (!document.hidden) { rondes = 0; ververs(); } });

function toon() { balans(); wereld(); btc(); voorstel(); resultaatKaart(); grafiek(); dividend(); toekomst(); posities(); verdeling(); logboek(); }

/* tabbladen */
function kies(naam) {
  document.body.dataset.tab = naam;
  ['inleg', 'portefeuille', 'toekomst', 'handel'].forEach(function (n) { el('tab-' + n).hidden = n !== naam; });
  document.querySelectorAll('[data-tab]').forEach(function (b) { if (b.tagName === 'BUTTON') b.setAttribute('aria-selected', b.dataset.tab === naam); });
  try { sessionStorage.setItem('tab', naam); } catch (e) {}
}
var melding;
function toast(t) { var x = el('toast'); x.textContent = t; x.hidden = false; clearTimeout(melding); melding = setTimeout(function () { x.hidden = true; }, 3000); }
function open_(d) { if (d.showModal) d.showModal(); else d.setAttribute('open', ''); }
function sluit(d) { if (d.close) d.close(); else d.removeAttribute('open'); }

/* aankoop en verkoop */
var verkoop = false;
// "AWHD" of een ISIN wordt het volledige symbool, als dat eenduidig is.
function bekendSymbool(x) {
  if (ISIN[x] && K[ISIN[x]]) return ISIN[x];
  var passend = Object.keys(K).filter(function (t) { return t.split(/[.\-]/)[0] === x; });
  return passend.length === 1 ? passend[0] : '';
}
// Eerder ingevoerd onder een onvolledig symbool: alsnog aan de koers koppelen.
function koppel() {
  if (!st) return;
  var alle = Object.keys(st.pos).concat(st.tx.map(function (r) { return r.t; }));
  var raak = false;
  alle.forEach(function (oud_) {
    var t = !K[oud_] && bekendSymbool(oud_);
    if (!t) return;
    var p = st.pos[oud_];
    if (p) {
      var q = st.pos[t];
      if (q) { q.q += p.q; q.k = q.k === null || p.k === null ? null : q.k + p.k; }
      else st.pos[t] = {q: p.q, k: p.k, g: K[t].g, s: sectorVan(t, K[t].g), n: K[t].n, lp: p.lp};
      delete st.pos[oud_];
    }
    st.tx.forEach(function (r) { if (r.t === oud_) { r.t = t; r.n = K[t].n; r.g = K[t].g; if (r.vorig) { r.vorig.g = K[t].g; r.vorig.s = sectorVan(t, K[t].g); r.vorig.n = K[t].n; } } });
    raak = true;
  });
  if (raak) bewaar();
}
function symbool(s) {
  // Accepteert "Naam (SYMBOOL)", een symbool of een exacte naam.
  s = s.trim();
  var m = s.match(/\(([^()]+)\)$/);
  if (m) s = m[1];
  var U = s.toUpperCase();
  if (K[U] || (st && st.pos[U])) return U;
  var op = Object.keys(K).filter(function (t) { return K[t].n.toLowerCase() === s.toLowerCase(); })[0] || bekendSymbool(U);
  return op || (/^[A-Z0-9.\-]{1,15}$/.test(U) ? U : '');
}
function soortKeuze(metPrijs) {
  var t = symbool(el('fonds').value), bekend = t && (K[t] || (st && st.pos[t]));
  el('nieuwfonds').hidden = !t || !!bekend;
  el('nieuwesector').hidden = el('sector').value !== '+';
  el('sectorveld').hidden = el('groep').value !== '5';
  if (metPrijs) el('prijs').value = t && prijs(t) !== null ? invoer(Math.round(prijs(t) * 10000) / 10000) : '';
  el('koop-info').textContent = t && st && st.pos[t] ? 'Je hebt er nu ' + AANTAL.format(st.pos[t].q) + '.' : '';
}
function zetKant(x) {
  verkoop = x;
  el('kant-koop').setAttribute('aria-pressed', !x);
  el('kant-verkoop').setAttribute('aria-pressed', x);
}
function handelen(t, naam, dag) {
  zetKant(false);
  el('fonds').value = t ? ((K[t] ? K[t].n : (st && st.pos[t] ? st.pos[t].n : naam)) + ' (' + t + ')') : '';
  el('aantal').value = ''; el('prijs').value = ''; el('kosten').value = ''; el('koop-fout').textContent = '';
  el('wanneer').value = vandaagIso(); el('wanneer').max = vandaagIso();
  var sectoren = Object.keys(K).map(function (x) { return K[x].s; }).concat(tickers().map(function (x) { return st.pos[x].s; }), ['Overig'])
    .filter(function (s, i, a) { return s && VASTE_SECTOR.indexOf(s) < 0 && a.indexOf(s) === i; }).concat(['Technologie', 'Defensie']).filter(function (s, i, a) { return a.indexOf(s) === i; }).sort();
  el('sector').innerHTML = sectoren.map(function (s) { return '<option>' + esc(s) + '</option>'; }).join('') + '<option value="+">Nieuwe sector…</option>';
  el('sector').value = 'Overig'; el('nieuwesector').value = ''; el('groep').value = '5';
  soortKeuze(true);
  el('bewaak').checked = !!(kanaal && dag); el('bewaakrij').hidden = !kanaal;
  open_(el('koop'));
}
el('koop').querySelector('form').addEventListener('submit', function (ev) {
  ev.preventDefault();
  var fout = function (x) { el('koop-fout').textContent = x; };
  var t = symbool(el('fonds').value), q = getal(el('aantal').value), p = getal(el('prijs').value);
  var kosten = el('kosten').value.trim() === '' ? 0 : getal(el('kosten').value);
  if (!t) return fout('Kies een aandeel, ETF of crypto uit de lijst, of typ het symbool.');
  if (!(q > 0)) return fout('Vul het aantal in, bijvoorbeeld 3 of 0,005.');
  if (!(p > 0)) return fout('Vul de prijs per stuk in euro in.');
  if (!(kosten >= 0)) return fout('De kosten moeten 0 of hoger zijn.');
  var datum = el('wanneer').value || vandaagIso();
  if (datum > vandaagIso()) return fout('De datum ligt in de toekomst.');
  if (st && st.imp && datum <= st.imp) return fout('Tot en met ' + datumNL(st.imp) + ' komt uit je DEGIRO-bestand. Importeer een nieuwer bestand of kies een latere datum.');
  if (!st) st = leeg_();
  var had = st.pos[t], vorig = had ? JSON.parse(JSON.stringify(had)) : null;
  var r = {t: t, q: q, p: p, eur: verkoop ? q * p - kosten : q * p + kosten, d: datumNL(datum), verkoop: verkoop, vorig: vorig};
  if (verkoop) {
    if (!had) return fout('Je hebt dit niet in je portefeuille.');
    if (q > had.q * (1 + 1e-9)) return fout('Je hebt er maar ' + AANTAL.format(had.q) + '.');
    var fractie = Math.min(1, q / had.q);
    if (had.k !== null) { r.winst = q * p - kosten - had.k * fractie; had.k -= had.k * fractie; }
    had.q -= q;
    r.n = had.n;
    if (had.q <= 1e-9) delete st.pos[t];
  } else {
    if (!had) {
      had = nieuwePositie(t, 0, 0);
      had.k = 0;
      if (!K[t]) {
        had.g = +el('groep').value;
        had.s = VASTE_SECTOR[had.g] || (el('sector').value === '+' ? el('nieuwesector').value.trim() || 'Overig' : el('sector').value);
      }
      st.pos[t] = had;
    }
    had.q += q;
    if (had.k !== null) had.k += q * p + kosten;
    had.lp = p;
    r.n = had.n;
  }
  r.g = had.g;
  st.tx.push(r);
  bewaar(); sluit(el('koop')); toon(); toast((verkoop ? 'Verkocht: ' : 'Gekocht: ') + r.n);
  if (kanaal && datum === vandaagIso()) {
    if (verkoop) { if (!st.pos[t]) bewaakBericht('verkoop', t, 0, r.n); }
    else if (el('bewaak').checked) bewaakBericht('koop', t, p, r.n);
  }
});

/* DEGIRO-import: het bestand wordt alleen op dit toestel gelezen. */
var ISIN = {
  NL0012866412: 'BESI.AS', IE00B1YZSC51: 'IQQY.DE', US04010L1035: 'ARCC', IE000I8KRLL9: 'SEC0.DE',
  IE0031442068: 'IUSA.AS', DE000A0S9GB0: '4GLD.DE', NL0010773842: 'NN.AS', US92892B1035: 'VOYG',
  DE0007164600: 'SAP.DE', GB0009895292: 'AZN.L', IE000OJ5TQP4: 'ASWC.DE', IE00BGV5VN51: 'XAIX.DE',
  US5949181045: 'MSFT', US67066G1040: 'NVDA', US09075F4046: 'BNGO', US09075F3055: 'BNGO',
  IE00BZ4BMM98: 'HDLV.MI', US69608A1088: 'PLTR', IE00BJ5JPG56: 'ICGA.DE', US0846707026: 'BRK-B',
  IE00B3RBWM25: 'VWRL.AS', IE00B0M62Y33: 'IAEX.AS', IE00B43HR379: 'QDVG.DE', IE000U9ODG19: '5J50.DE',
  IE000LEIJUY9: 'AWHD.DE', US29415C1018: 'EOSE', US92343V1044: 'VZ', IE00BZCQB185: 'QDV5.DE', NL0000888691: 'AMG.AS'
};
function csvRegels(tekst) {
  var regels = [], rij = [], veld = '', q = false, sep = /^[^\n]*;/.test(tekst) ? ';' : ',';
  for (var i = 0; i < tekst.length; i++) {
    var c = tekst[i];
    if (q) { if (c === '"') { if (tekst[i + 1] === '"') { veld += '"'; i++; } else q = false; } else veld += c; }
    else if (c === '"') q = true;
    else if (c === sep) { rij.push(veld); veld = ''; }
    else if (c === '\n') { rij.push(veld); regels.push(rij); rij = []; veld = ''; }
    else if (c !== '\r') veld += c;
  }
  if (veld || rij.length) { rij.push(veld); regels.push(rij); }
  return regels;
}
function leesDegiro(tekst) {
  var regels = csvRegels(tekst.replace(/^\ufeff/, '')), kop = regels.shift() || [];
  var kol = function (begin) { for (var i = 0; i < kop.length; i++) if (kop[i].indexOf(begin) === 0) return i; return -1; };
  var k = {d: kol('Datum'), tijd: kol('Tijd'), n: kol('Product'), isin: kol('ISIN'), q: kol('Aantal'), totaal: kol('Totaal'), id: kol('Order')};
  if (k.d < 0 || k.n < 0 || k.q < 0 || k.totaal < 0 || k.isin < 0) throw new Error('Dit is niet het bestand Transacties van DEGIRO (Nederlandstalig, CSV).');
  var rijen = regels.map(function (r, i) {
    var q = getal(r[k.q] || ''), totaal = getal(r[k.totaal] || '');
    if (!/^\d\d-\d\d-\d{4}$/.test(r[k.d] || '') || isNaN(q) || !q) return null;
    var naam = r[k.n], isin = r[k.isin], t = naam === 'BITCOIN' ? 'BTC-EUR' : ISIN[isin] || isin;
    return {t: t, isin: isin, naam: naam, q: q, eur: isNaN(totaal) ? 0 : totaal, d: r[k.d], iso: isoVan(r[k.d]), tijd: r[k.tijd] || '', actie: k.id > -1 && !r[r.length - 1], i: i};
  }).filter(Boolean);
  if (!rijen.length) throw new Error('Geen transacties gevonden in dit bestand.');
  // Splitsing: oude aantallen omrekenen naar nieuwe stukken, zoals Yahoo de koersen ook omrekent.
  var acties = {};
  rijen.forEach(function (r) { if (r.actie) (acties[r.t + '|' + r.iso] = acties[r.t + '|' + r.iso] || []).push(r); });
  Object.keys(acties).forEach(function (sleutel) {
    var groep = acties[sleutel], eraf = 0, erbij = 0;
    groep.forEach(function (r) { if (r.q < 0) eraf -= r.q; else erbij += r.q; });
    if (!eraf || !erbij) return;
    var t = groep[0].t, datum = groep[0].iso;
    rijen.forEach(function (r) { if (r.t === t && r.iso < datum) r.q *= erbij / eraf; });
    groep.forEach(function (r) { r.weg = true; });
  });
  return rijen.filter(function (r) { return !r.weg; })
    .sort(function (a, b) { return a.iso.localeCompare(b.iso) || a.tijd.localeCompare(b.tijd) || b.i - a.i; });
}
function uitBestand(rijen) {
  var nieuw = {start: st && st.start, doel: (st || leeg_()).doel, pos: {}, tx: [], imp: rijen[rijen.length - 1].iso};
  var boek = function (r, hand) {
    var p = nieuw.pos[r.t], q = Math.abs(r.q), eur = Math.abs(r.eur), koop = hand ? !r.verkoop : r.q > 0;
    if (!p) {
      p = nieuw.pos[r.t] = nieuwePositie(r.t, 0, 0);
      p.k = 0;
      if (!K[r.t]) { p.n = r.naam || r.n; if (/ETF|UCITS|ETC/.test(p.n)) { p.g = 0; p.s = sectorVan(r.t, 0); } }
      if (r.g !== undefined) { p.g = r.g; p.s = r.s; p.n = r.n; }
    }
    var tx = {t: r.t, n: p.n, g: p.g, q: q, p: hand ? r.p : eur / q, eur: eur, d: r.d, verkoop: !koop};
    if (hand) tx.hand = true; else tx.imp = true;
    if (koop) { p.q += q; if (p.k !== null) p.k += eur; p.lp = tx.p; }
    else {
      var deel = p.q ? Math.min(1, q / p.q) : 0;
      if (p.k !== null) { tx.winst = eur - p.k * deel; p.k -= p.k * deel; }
      p.q -= q;
    }
    nieuw.tx.push(tx);
    if (p.q <= 1e-7) delete nieuw.pos[r.t];
  };
  rijen.forEach(function (r) { boek(r); });
  // Zelf ingevoerd na het laatste moment in het bestand blijft staan.
  if (st) st.tx.filter(function (r) { return !r.imp && !r.vast && isoVan(r.d) > nieuw.imp; }).forEach(function (r) {
    var oudP = st.pos[r.t] || r.vorig;
    boek({t: r.t, q: r.q, p: r.p, eur: r.eur || r.q * r.p, d: r.d, verkoop: r.verkoop, n: r.n, g: r.g !== undefined ? r.g : oudP && oudP.g, s: oudP ? oudP.s : sectorVan(r.t, r.g || 5)}, true);
  });
  return nieuw;
}
function importeer(tekst) {
  try {
    var nieuw = uitBestand(leesDegiro(tekst));
    var n = Object.keys(nieuw.pos).length;
    if (st && tickers().length && !window.confirm(nieuw.tx.length + ' transacties gevonden, ' + n + ' posities. Dit vervangt wat nu op dit toestel staat. Doorgaan?')) return;
    st = nieuw;
    bewaar(); toon(); toast('Geïmporteerd: ' + nieuw.tx.length + ' transacties');
  } catch (e) { window.alert(e.message); }
}
document.addEventListener('change', function (ev) {
  if (ev.target.id !== 'bestand' || !ev.target.files[0]) return;
  var lezer = new FileReader();
  lezer.onload = function () { importeer(String(lezer.result)); };
  lezer.readAsText(ev.target.files[0]);
  ev.target.value = '';
});

/* positie aanpassen en doelen */
var wijzig = null;
var DOELVELDEN = [['h0', 'ETF\'s (% van totaal)'], ['h1', 'Aandelen (% van totaal)'], ['h2', 'Crypto (% van totaal)'],
  ['e0', 'Breed gespreid (% van ETF\'s)'], ['e1', 'Defensie (% van ETF\'s)'], ['e2', 'Halfgeleiders (% van ETF\'s)'], ['e3', 'AI en big data (% van ETF\'s)'], ['e4', 'Goud (% van ETF\'s)']];
function veld(id, label, w) { return '<label for="' + id + '">' + label + '</label><input id="' + id + '" inputmode="decimal" autocomplete="off" value="' + w + '">'; }
function bewerk(t) {
  wijzig = t;
  var d = doelen(), p = t && st.pos[t];
  el('bewerk').querySelector('h3').textContent = t ? p.n : 'Mijn doelen';
  el('bewerk').querySelector('.meta').textContent = t ? 'Neem aantal en GAK over uit DEGIRO. Aantal 0 verwijdert de positie.' : 'De hoofdverdeling en de ETF-thema\'s tellen elk op tot 100.';
  el('velden').innerHTML = t ? veld('wq', 'Aantal', invoer(p.q)) + veld('wg', 'GAK in euro (per stuk)', p.k === null ? '' : invoer(Math.round(p.k / p.q * 10000) / 10000))
    : DOELVELDEN.map(function (f) { return veld(f[0], f[1], d[f[0][0]][+f[0][1]]); }).join('');
  el('bewerk-fout').textContent = '';
  open_(el('bewerk'));
}
el('bewerk').querySelector('form').addEventListener('submit', function (ev) {
  ev.preventDefault();
  var fout = function (x) { el('bewerk-fout').textContent = x; };
  if (wijzig) {
    var q = getal(el('wq').value), gtekst = el('wg').value.trim(), gak = gtekst === '' ? null : getal(gtekst), p = st.pos[wijzig];
    if (!(q >= 0)) return fout('Vul een aantal van 0 of hoger in.');
    if (gak !== null && !(gak > 0)) return fout('De GAK moet boven 0 zijn, of leeg.');
    if (q === 0) delete st.pos[wijzig]; else { p.q = q; p.k = gak === null ? null : q * gak; }
    // Eerdere aankopen zitten in deze nieuwe stand; wissen zou die terugdraaien.
    st.tx.forEach(function (r) { if (r.t === wijzig) r.vast = true; });
  } else {
    var w = DOELVELDEN.map(function (f) { var s = el(f[0]).value.trim(); return s === '' ? 0 : getal(s); });
    if (w.some(function (x) { return !(x >= 0); })) return fout('Gebruik alleen getallen van 0 of hoger.');
    var h = w.slice(0, 3), e = w.slice(3);
    if (Math.abs(som(h) - 100) > .01) return fout('De hoofdverdeling is samen ' + som(h) + ', dat moet 100 zijn.');
    if (Math.abs(som(e) - 100) > .01) return fout('De ETF-thema\'s zijn samen ' + som(e) + ', dat moet 100 zijn.');
    st.doel = {h: h, e: e};
  }
  bewaar(); sluit(el('bewerk')); toon(); toast('Opgeslagen');
});

function mijnLink() {
  return location.href.split('#')[0] + '#p=' + tickers().map(function (t) {
    var p = st.pos[t], n = function (x) { return String(Math.round(x * 1e8) / 1e8); };
    return t + ':' + n(p.q) + (p.k === null ? '' : ':' + n(p.k / p.q));
  }).join(',');
}

document.addEventListener('click', function (ev) {
  var b = ev.target.closest('button');
  if (!b) return;
  var d = b.dataset;
  if (d.tab) { kies(d.tab); window.scrollTo(0, 0); }
  else if (d.periode) { periode = d.periode; try { sessionStorage.setItem('periode', periode); } catch (e) {} grafiek(); }
  else if (b.hasAttribute('data-import')) el('bestand').click();
  else if (d.handel !== undefined) handelen(d.handel, d.naam, d.dag);
  else if (d.kant) zetKant(d.kant === 'verkoop');
  else if (d.wijzig) bewerk(d.wijzig);
  else if (b.hasAttribute('data-doelen')) { if (!st) st = leeg_(); bewerk(null); }
  else if (b.hasAttribute('data-sluit')) sluit(b.closest('dialog'));
  else if (b.hasAttribute('data-kopie')) {
    var link = mijnLink(), hand = function () { window.prompt('Kopieer en bewaar deze link:', link); };
    if (navigator.clipboard) navigator.clipboard.writeText(link).then(function () { toast('Link gekopieerd'); }, hand); else hand();
  }
  else if (d.wis !== undefined) {
    var r = st.tx.splice(+d.wis, 1)[0];
    if (r.vorig) st.pos[r.t] = r.vorig; else delete st.pos[r.t];
    bewaar(); toon(); toast('Gewist');
  }
  else if (d.teken) {
    var i = el(d.teken), s = i.value.trim();
    i.value = s.charAt(0) === '-' ? s.slice(1) : '-' + s.replace(/^\+/, '');
    zone(i); i.focus();
  }
});
document.addEventListener('input', function (ev) {
  if (ev.target.dataset.zone !== undefined) zone(ev.target);
  else if (ev.target.id === 'fonds') soortKeuze(true);
});
document.addEventListener('change', function (ev) { if (ev.target.id === 'keuze') { keuze = ev.target.value; grafiek(); } });
document.addEventListener('change', function (ev) { if (ev.target.id === 'groep' || ev.target.id === 'sector') soortKeuze(false); });
window.addEventListener('hashchange', function () { leesLink(); toon(); });

/* start */
el('fondsen').innerHTML = Object.keys(K).sort(function (a, b) { return K[a].n.localeCompare(K[b].n); })
  .map(function (t) { return '<option value="' + esc(K[t].n + ' (' + t + ')') + '"></option>'; }).join('');
var nu = new Date(), iso = nu.getFullYear() + '-' + ('0' + (nu.getMonth() + 1)).slice(-2) + '-' + ('0' + nu.getDate()).slice(-2);
el('datum').textContent = 'Bijgewerkt ' + D.dag;
leesLink();
var banners = D.meldingen.slice();
if (iso > D.iso && nu.getDay() % 6 && nu.getHours() >= 9) banners.unshift('Deze lijst is van ' + D.dag + '. Controleer onder Actions op GitHub of de run van vandaag is gelukt.');
if (!st && (oudeLink || oud)) banners.unshift('De portefeuille werkt nu met aantallen en prijzen. Open je nieuwe persoonlijke link.');
if (oud && oud.log && oud.log.length) banners.push('Eerder ingevoerd in euro\'s, voer dit zo nodig opnieuw in met aantal en prijs: ' + oud.log.map(function (r) { return (r.n || r.t) + ' ' + EUR.format(r.b); }).join(', ') + '.');
el('banners').innerHTML = banners.map(function (m) { return '<p class="banner">' + esc(m) + '</p>'; }).join('');
el('voet').textContent = 'Niet meegenomen: ' + (D.gemist.join(', ') || 'geen') + '. Koersen van Yahoo Finance, zonder dividend. Scores zijn eigen vuistregels, geen persoonlijk advies.';
koppel();
toon();
handel();
ververs();
setInterval(ververs, 60000);
var start = 'inleg';
try { start = sessionStorage.getItem('tab') || start; } catch (e) {}
kies(el('tab-' + start) ? start : 'inleg');
})();
</script>
</body>
</html>
"""


def pagina(data, vandaag, haal_cijfers=cijferdatums, haal_nieuws=haal_nieuwsberichten, info=haal_info, extra=(), lang=None):
    rijen, gemist, meldingen, bruikbaar = [], [], [], 0

    def actueel(t):
        a = analyse(data[t][data[t].index.date < vandaag]) if t in data else None
        return a if a and (vandaag - a["datum"]).days <= 5 else None

    def naam(t):
        i = info(t) or {}
        return i.get("longName") or i.get("shortName") or t

    for markt, lijst in (("Europa", EUROPA), ("VS", VS)):
        index = actueel(INDEX[markt])
        if index is None:
            meldingen.append(f"{markt}: indexdata ontbreekt, het marktfilter is niet toegepast.")
        elif index["koers"] < index["sma200"]:
            meldingen.append(f"{markt}: de index staat onder zijn 200-daags gemiddelde, dus geen handelskandidaten.")
        for t in lijst:
            a = actueel(t)
            if a is None:
                gemist.append(t)
                continue
            bruikbaar += 1
            if a["koers"] > a["sma200"] and (index is None or index["koers"] >= index["sma200"]):
                rijen.append((t, a))
    if not bruikbaar:
        raise SystemExit("Geen bruikbare koersdata; pagina niet bijgewerkt.")

    handel = []
    for t, a in sorted(rijen, key=lambda x: x[1]["rsi"]):
        if len(handel) == 5:
            break
        datums = haal_cijfers(t)
        if datums and cijfers_binnenkort(datums, vandaag):
            continue
        berichten = haal_nieuws(t)
        handel.append(dict(
            t=t, naam=naam(t), rsi=float(a["rsi"]), alarm=waarschuwing(berichten), nieuws=berichten,
            koers=prijs(t, a["koers"]), datum=f"{a['datum']:%d-%m}", smaP=round(float(a["naar_sma5"]), 2),
            sma=f"{a['naar_sma5']:+.1f}%".replace(".", ","), atr=round(float(a["atr"]), 2),
            atrT=f"{a['atr']:.1f}%".replace(".", ","), cijfers="Niet binnenkort" if datums else "Onbekend"))

    fund = {}
    for t in dict.fromkeys(EUROPA + VS + EXTRA):
        score, cijfers = fundamenteel(info(t))
        fund[t] = dict(naam=naam(t), score=score, cijfers=cijfers)

    # Instapkandidaten: stijgende trend en fundamenteel minstens 40.
    per_sector = {}
    for t, sector in SECTOR.items():
        a = actueel(t)
        kwaliteit = fund.get(t, {}).get("score")
        if a and a["koers"] > a["sma200"] and kwaliteit is not None and kwaliteit >= 40:
            per_sector.setdefault(sector, []).append((round((instapscore(a) + kwaliteit) / 2), t, a))
    kandidaten = []
    for sector, lijst in per_sector.items():
        for score, t, a in sorted(lijst, key=lambda x: x[0], reverse=True)[:3]:
            berichten = haal_nieuws(t)
            if not waarschuwing(berichten):
                kandidaten.append(dict(
                    t=t, naam=fund[t]["naam"], sector=sector, score=score, instap=instapscore(a),
                    fund=fund[t]["score"], cijfers=fund[t]["cijfers"], rsi=round(float(a["rsi14"])),
                    top=round(float(a["onder_top"])), koers=prijs(t, a["koers"]),
                    datum=f"{a['datum']:%d-%m}", nieuws=berichten))

    w = actueel(WERELD)
    wereld = dict(niveau=buitenkans(w))
    if w:
        wereld.update(koers=prijs(WERELD, w["koers"]), datum=f"{w['datum']:%d-%m}",
                      top=round(float(w["onder_top"])), rsi=round(float(w["rsi14"])))

    toek = toekomst_data()
    gevolgd = {k["t"]: k for k in toek["eerder"] + toek["bedrijven"]}
    koersen = {}
    for t in dict.fromkeys(EUROPA + VS + EXTRA + list(FONDSEN) + list(extra) + list(gevolgd)):
        c = naar_euro(data, t, vandaag)
        if c is None:
            continue
        if t in FONDSEN:
            titel, groep = FONDSEN[t]
        elif t in gevolgd:
            titel, groep = gevolgd[t]["naam"], 5
        else:
            titel, groep = fund[t]["naam"] if t in fund else naam(t), 5
        koersen[t] = dict(verloop(c), n=titel, g=groep, s=SECTOR.get(t) or OVERIGE_SECTOREN.get(t) or gevolgd.get(t, {}).get("sector") or "Overig")

    hist = historie(data if lang is None else lang, list(koersen), vandaag)

    vooruit = toekomst(data, toek["bedrijven"], haal_nieuws, info)

    div = dividenden(data if lang is None else lang, list(koersen), vandaag)

    gegevens = dict(dividend=div, toekomst=vooruit, stand=toek["stand"], wijzigingen=toek["wijzigingen"], hist=hist, koersen=koersen, dag=f"{vandaag:%d-%m-%Y}", iso=vandaag.isoformat(), meldingen=meldingen, gemist=gemist,
                    handel=handel, kandidaten=kandidaten, fund=fund, wereld=wereld,
                    btc=btc_signaal(data[BTC], vandaag) if BTC in data else None,
                    fundOk=any(f["score"] is not None for f in fund.values()))
    # "<" ontsnappen, zodat tekst van buiten nooit een script-tag kan sluiten.
    return SJABLOON.replace("__DATA__", json.dumps(gegevens).replace("<", "\\u003c"))


def main():
    import yfinance as yf

    extra = volglijst()
    toek = toekomst_data()
    extra += [k["t"] for k in toek["eerder"] + toek["bedrijven"]]
    alle = list(dict.fromkeys(EUROPA + VS + EXTRA + list(INDEX.values()) + list(FONDSEN) + extra
                              + [f"EUR{m}=X" for m in WISSEL]))
    data = yf.download(alle, period="2y", group_by="ticker", auto_adjust=True, progress=False, threads=False)
    beschikbaar = {t: data[t] for t in alle if t in data.columns.get_level_values(0)}
    vandaag = dt.datetime.now(ZoneInfo("Europe/Amsterdam")).date()
    # Lange historie apart, alleen voor de rendementsgrafiek.
    volgen = [t for t in alle if not t.startswith("^")]
    lang = yf.download(volgen, period="10y", group_by="ticker", auto_adjust=False, actions=True, progress=False, threads=False)
    lang = {t: lang[t] for t in volgen if t in lang.columns.get_level_values(0)}
    # Controleregels in het logboek: zo is een verkeerde munt te zien.
    for t, lijst in dividenden(lang, list(FONDSEN) + ["ARCC", "AZN.L", "NN.AS", "MSFT", "SAP.DE"], vandaag).items():
        print("DIV", t, lijst[-4:])
    uit = pagina(beschikbaar, vandaag, extra=extra, lang=lang)
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(uit, encoding="utf-8")


if __name__ == "__main__":
    main()
