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
nav div{max-width:600px;margin:0 auto;display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
nav button{border:0;background:none;color:var(--muted)}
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
    <h2>Hoofdverdeling</h2>
    <p class="hint">Bedragen bewegen niet mee met de koers. Werk ze bij na een blik in DEGIRO.</p>
    <div id="verdeling"></div>
    <h2>ETF's per thema</h2>
    <p class="hint">Percentages van je ETF-deel. De streep is je doel.</p>
    <div id="themas"></div>
    <h2>Sectorlimieten</h2>
    <p class="hint">Aandelen en thema-ETF's samen. Boven de streep komt een sector niet in het voorstel. Techniek binnen je S&amp;P 500-ETF telt niet mee.</p>
    <div id="sectoren"></div>
    <h2>Mijn aandelen</h2>
    <p class="hint">Vuistregels, niet per sector gecorrigeerd. Weinig zeggend voor verzekeraars en kredietverstrekkers.</p>
    <div id="mijn"></div>
    <h2>Aankopen</h2>
    <div id="log"></div>
  </section>

  <section id="tab-handel" role="tabpanel">
    <h2>Handelskandidaten</h2>
    <p class="hint">Voor enkele dagen, niet voor één dag. Verkoop bij een slot boven het 5-daags gemiddelde. Niet getest op rendement.</p>
    <div id="handel"></div>
  </section>

  <footer id="voet"></footer>
</main>

<nav aria-label="Onderdelen"><div role="tablist">
  <button role="tab" data-tab="inleg">Inleg</button>
  <button role="tab" data-tab="portefeuille">Portefeuille</button>
  <button role="tab" data-tab="handel">Handel</button>
</div></nav>

<dialog id="koop">
  <form method="dialog" novalidate>
    <h3 id="koop-titel"></h3>
    <p class="meta">Het bedrag telt mee in je verdeling.</p>
    <div class="chips"><button type="button" data-chip="100">€100</button><button type="button" data-chip="200">€200</button><button type="button" data-chip="300">€300</button></div>
    <label for="bedrag">Bedrag in euro</label>
    <input id="bedrag" inputmode="decimal" autocomplete="off">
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
// Posities: [naam, kleur, sector]. De eerste vijf zijn ETF's.
var POS = [['Breed gespreid', 'breed'], ['Defensie', 'def', 'Defensie'], ['Halfgeleiders', 'chips', 'Technologie'], ['AI en big data', 'ai', 'Technologie'], ['Goud', 'metaal'], ['Aandelen', 'los'], ['Crypto', 'btc']];
var HOOFD = [['ETF\'s', 'etf', [0, 1, 2, 3, 4]], ['Aandelen', 'los', [5]], ['Crypto', 'btc', [6]]];
var STANDAARD = {h: [80, 15, 5], e: [75, 5, 4, 4, 12]};
var MAXIMUM = {'Technologie': 20, 'Defensie': 8, 'Financieel': 15};
var EUR = new Intl.NumberFormat('nl-NL', {style: 'currency', currency: 'EUR', maximumFractionDigits: 0});

function el(id) { return document.getElementById(id); }
function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return '&#' + c.charCodeAt(0) + ';'; }); }
function som(a) { return a.reduce(function (x, y) { return x + y; }, 0); }
function getal(s) {
  // "1.234,50", "1234,5", "-2.1" en "200" worden een getal; al het andere niet.
  s = String(s).replace(/[€\s%]/g, '').replace('\u2212', '-');
  if (/^[+-]?\d{1,3}(\.\d{3})+(,\d+)?$/.test(s)) s = s.replace(/\./g, '');
  s = s.replace(',', '.');
  return /^[+-]?(\d+(\.\d*)?|\.\d+)$/.test(s) ? Number(s) : NaN;
}
function pct(x) { return x.toFixed(1).replace('.', ',') + '%'; }

/* opslag: blijft op dit toestel */
var st = null;
try { st = JSON.parse(localStorage.getItem('pf')); } catch (e) {}
if (st && !(Array.isArray(st.v) && (st.v.length === 5 || st.v.length === 7) && Array.isArray(st.log))) st = null;
// Oude indeling [breed, thema, aandelen, goud, bitcoin] omzetten naar de nieuwe.
function omzetten(o) {
  var t = o.v[1] / 3;
  o.v = [o.v[0], t, t, t, o.v[3], o.v[2], o.v[4]];
  o.log.forEach(function (r) { r.i = [0, 1, 5, 4, 6][r.i]; });
  if (o.s) o.s = [Math.max(0, o.s[0] - 2 * t), Math.max(0, o.s[1] - t), o.s[2]];
  o.geschat = true;
  return o;
}
if (st && st.v.length === 5) st = omzetten(st);
function doelen() { return (st && st.doel) || STANDAARD; }
function bewaar() { try { if (st) localStorage.setItem('pf', JSON.stringify(st)); } catch (e) {} }
function leesLink() {
  // Nieuwe link: #v=7 bedragen&h=symbolen&a=sectorbedragen van alleen aandelen.
  var m = location.hash.match(/^#v=(\d+(?:,\d+){6})(?:&h=([A-Z0-9.,-]+))?(?:&a=(\d+,\d+,\d+))?$/);
  if (m) {
    if (!st || st.start !== m[1]) {
      var oud = st;
      st = {start: m[1], v: m[1].split(',').map(Number), log: oud ? oud.log : [], doel: oud && oud.doel};
      // Aankopen die nog niet in de oude bedragen verwerkt waren, tellen weer mee.
      st.log.forEach(function (r) { if (!r.vast) st.v[r.i] += r.b; });
    }
    if (m[2] && !st.sBewerkt) st.h = m[2].split(',');
    if (m[3] && !st.sBewerkt) st.s = m[3].split(',').map(Number);
    bewaar();
    return;
  }
  // Oude link: alleen gebruiken als er nog niets is opgeslagen.
  var o = location.hash.match(/^#b=(\d+(?:,\d+){4})(?:&h=([A-Z0-9.,-]+))?(?:&s=(\d+,\d+,\d+))?$/);
  if (o && !st) {
    st = omzetten({start: o[1], v: o[1].split(',').map(Number), log: [], h: o[2] && o[2].split(','), s: o[3] && o[3].split(',').map(Number)});
    bewaar();
  }
}

function totaal() { return st ? som(st.v) : 0; }
function bijgekocht(sector) { return st ? som(st.log.filter(function (r) { return r.s === sector; }).map(function (r) { return r.b; })) : 0; }
function nieuwGekocht(sector) { return st ? som(st.log.filter(function (r) { return r.s === sector && !r.vast; }).map(function (r) { return r.b; })) : 0; }
function sectorDeel(sector) {
  var i = Object.keys(MAXIMUM).indexOf(sector);
  if (i < 0 || !st || !st.s || !totaal()) return null;
  var etf = som(POS.map(function (p, j) { return p[2] === sector ? st.v[j] : 0; }));
  return 100 * (st.s[i] + nieuwGekocht(sector) + etf) / totaal();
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
  return '<dl class="facts">' + f.map(function (x) { return '<div><dt>' + esc(x[0]) + '</dt><dd>' + esc(x[1]) + '</dd></div>'; }).join('') + '</dl>';
}
function meter(label, v) { return '<span>' + label + '</span><span class="meter"><i style="width:' + v + '%"></i></span><b>' + v + '</b>'; }
function leeg(tekst, knop) { return '<div class="card"><p>' + tekst + '</p>' + (knop ? '<button class="primary" data-bewerk>Vul je bedragen in</button>' : '') + '</div>'; }

/* kop */
function balans() {
  if (!st || !totaal()) {
    el('balans').innerHTML = '<p class="num total">Jouw balans</p><p class="sub">Vul eenmalig je bedragen in, of open je persoonlijke link.</p><p class="next"><button class="primary" data-bewerk>Vul je bedragen in</button></p>';
    return;
  }
  var t = totaal();
  var doel = doelen();
  var deel = HOOFD.map(function (h) { return som(h[2].map(function (i) { return st.v[i]; })); });
  var nu = HOOFD.map(function (h, i) { return '<i style="flex:0 0 ' + (100 * deel[i] / t) + '%;background:var(--' + h[1] + ')"></i>'; }).join('');
  var streef = HOOFD.map(function (h, i) { return '<i style="flex:0 0 ' + doel.h[i] + '%;background:var(--' + h[1] + ')"></i>'; }).join('');
  var gaten = HOOFD.map(function (h, i) { return [h[0], doel.h[i] / 100 * t - deel[i]]; }).sort(function (a, b) { return b[1] - a[1]; })[0];
  var etf = deel[0], thema = [0, 1, 2, 3, 4].map(function (i) { return [POS[i][0], doel.e[i] / 100 * etf - st.v[i]]; }).sort(function (a, b) { return b[1] - a[1]; })[0];
  el('balans').innerHTML = '<p class="num total">' + EUR.format(t) + '</p><p class="sub">Verdeling nu, met je doel eronder</p>' +
    '<div class="bars" role="img" aria-label="' + esc(HOOFD.map(function (h, i) { return h[0] + ' ' + pct(100 * deel[i] / t); }).join(', ')) + '"><span>Nu</span><div class="bar">' + nu + '</div><span>Doel</span><div class="bar goal">' + streef + '</div></div>' +
    '<p class="legend">' + HOOFD.map(function (h, i) { return '<span style="--c:var(--' + h[1] + ')">' + esc(h[0]) + ' ' + Math.round(100 * deel[i] / t) + '%</span>'; }).join('') + '</p>' +
    '<p class="next">' + (gaten[1] > 1 ? 'Grootste gat: <b>' + esc(gaten[0]) + '</b>, ' + EUR.format(gaten[1]) + ' onder je doel.' : 'Je hoofdverdeling zit op doel.') +
    (thema[1] > 1 ? '<br>Binnen ETF\'s: <b>' + esc(thema[0]) + '</b> heeft de meeste ruimte.' : '') + '</p>';
}

/* inleg */
function wereld() {
  var w = D.wereld;
  var light_ = w.niveau === 2 ? seal('GOUD') : w.niveau === 1 ? light('wait', 'Lichte kans') : light('none', 'Gewoon inleggen');
  el('wereld').innerHTML = '<article class="card' + (w.niveau === 2 ? ' gold' : '') + '"><div class="head"><div class="who"><h3>Wereld-ETF</h3><p class="meta">VWCE, FTSE All-World</p></div>' +
    (w.koers ? '<div class="rsi"><span class="num" style="font-size:1.35rem">' + esc(w.koers) + '</span><small>slot ' + esc(w.datum) + '</small></div>' : '') + '</div>' + light_ +
    (w.koers ? '<p class="meta">' + w.top + '% onder de jaartop, RSI ' + w.rsi + '</p>' : '<p class="meta">Geen actuele koers.</p>') +
    '<button class="primary" data-koop="VWCE" data-naam="Wereld-ETF" data-groep="0">Gekocht</button></article>';
}
function btc() {
  var b = D.btc, t = totaal(), doel = doelen().h[2];
  var ruimte = st && t ? doel / 100 * t - st.v[6] : null;
  var kop = '<div class="head"><div class="who"><h3>Bitcoin</h3><p class="meta">BTC in euro</p></div>' +
    (b ? '<div class="rsi"><span class="num" style="font-size:1.35rem">' + esc(b.koers) + '</span><small>slot ' + esc(b.datum) + '</small></div>' : '') + '</div>';
  if (!b) { el('btc').innerHTML = '<article class="card">' + kop + '<p class="meta">Geen actuele koers.</p></article>'; return; }
  var tekst = {goud: 'GOUD', go: 'Gunstig: onder het 200-daags gemiddelde', wait: 'Neutraal', stop: 'Oververhit: niet najagen'}[b.niveau];
  var vol = ruimte !== null && ruimte <= 0;
  var advies = ruimte === null ? '' : vol
    ? light('stop', 'Niet bijkopen: crypto is ' + pct(100 * st.v[6] / t) + ', je doel is ' + doel + '%')
    : light('go', 'Ruimte voor ' + EUR.format(ruimte) + ' tot je doel van ' + doel + '%');
  el('btc').innerHTML = '<article class="card' + (b.niveau === 'goud' && !vol ? ' gold' : '') + '">' + kop +
    '<p class="meta" style="margin-top:12px">Koerssignaal</p>' + (b.niveau === 'goud' ? seal('GOUD') : light(b.niveau, tekst)) +
    (ruimte === null ? '' : '<p class="meta" style="margin-top:12px">Jouw balans</p>' + advies) +
    facts([['Onder jaartop', b.top + '%'], ['RSI (14 dagen)', b.rsi], ['Tegenover 200 dagen', b.gem]]) +
    '<button class="' + (vol ? '' : 'primary') + '" style="width:100%;margin-top:14px" data-koop="Bitcoin" data-naam="Bitcoin" data-groep="6">Gekocht</button></article>';
}
function isGoud(k) { return k.score >= 80 && k.instap >= 75 && k.fund >= 70; }
function voorstel() {
  var lijst = D.kandidaten.filter(function (k) {
    var d = sectorDeel(k.sector);
    return !(k.sector in MAXIMUM) || (d !== null && d < MAXIMUM[k.sector]);
  }).sort(function (a, b) { return bijgekocht(a.sector) - bijgekocht(b.sector) || b.score - a.score; });
  var gehad = {};
  var top = lijst.filter(function (k) { if (gehad[k.sector]) return false; gehad[k.sector] = true; return true; }).slice(0, 3);
  if (!top.length) {
    el('voorstel').innerHTML = leeg(D.fundOk ? 'Vandaag geen aandeel met een goed instapmoment. Wachten is ook een keuze.' : 'Yahoo gaf vandaag geen bedrijfscijfers, dus er is geen voorstel. Draai de workflow later opnieuw.');
    return;
  }
  el('voorstel').innerHTML = top.map(function (k) {
    var cls = k.score >= 70 ? 'go' : k.score >= 55 ? 'wait' : 'stop';
    var heb = st && st.h && st.h.indexOf(k.t) > -1;
    return '<article class="card' + (isGoud(k) ? ' gold' : '') + '"><div class="head"><div class="who"><h3>' + esc(k.naam) + '</h3><p class="meta">' + esc(k.t) + ', ' + esc(k.sector.toLowerCase()) + (heb ? ', heb je al' : '') + '</p>' +
      (isGoud(k) ? seal('GOUD') : light(cls, cls === 'go' ? 'Sterk' : cls === 'wait' ? 'Redelijk' : 'Matig')) + '</div>' +
      '<div class="dial ' + cls + '" style="--v:' + k.score + '" role="img" aria-label="Totaalscore ' + k.score + ' van 100"><b>' + k.score + '</b></div></div>' +
      '<div class="meters">' + meter('Instapmoment', k.instap) + meter('Fundamenteel', k.fund) + '</div>' +
      facts(k.cijfers.concat([['Onder jaartop', k.top + '%'], ['RSI (14 dagen)', k.rsi], ['Slot ' + k.datum, k.koers]])) +
      (bijgekocht(k.sector) ? '<p class="meta" style="margin-top:10px">Al ' + EUR.format(bijgekocht(k.sector)) + ' bijgekocht in deze sector.</p>' : '') +
      nieuws(k.nieuws) + '<button class="primary" data-koop="' + esc(k.t) + '" data-naam="' + esc(k.naam) + '" data-sector="' + esc(k.sector) + '" data-groep="5">Gekocht</button></article>';
  }).join('');
}

/* portefeuille */
function rij(naam, waarde, basis, doel, kleur, knop) {
  var nu = basis ? 100 * waarde / basis : 0, gat = doel / 100 * basis - waarde;
  return '<div class="row"><b>' + esc(naam) + '</b><b class="r">' + EUR.format(waarde) + '</b><span>' + pct(nu) + ', doel ' + doel + '%</span><span class="r">' +
    (Math.abs(gat) < basis * .01 ? 'op doel' : EUR.format(Math.abs(gat)) + (gat > 0 ? ' te weinig' : ' te veel')) + '</span>' +
    '<div class="cap" style="--c:var(--' + kleur + ')"><i style="width:' + Math.min(100, nu) + '%"></i><u style="left:' + Math.min(100, doel) + '%"></u></div>' + (knop || '') + '</div>';
}
function verdeling() {
  if (!st || !totaal()) { el('verdeling').innerHTML = leeg('Nog geen bedragen.', true); el('themas').innerHTML = ''; return; }
  var t = totaal(), doel = doelen(), etf = som(st.v.slice(0, 5));
  el('verdeling').innerHTML = (st.geschat ? '<p class="banner">Je thema-ETF\'s zijn gelijk verdeeld over drie thema\'s. Tik op Bedragen aanpassen om de echte bedragen in te vullen.</p>' : '') +
    '<div class="card rows">' + HOOFD.map(function (h, i) { return rij(h[0], som(h[2].map(function (j) { return st.v[j]; })), t, doel.h[i], h[1]); }).join('') + '</div>' +
    '<div class="actions" style="grid-template-columns:1fr 1fr"><button data-bewerk>Bedragen aanpassen</button><button data-doelen>Doelen aanpassen</button></div>';
  el('themas').innerHTML = '<div class="card rows">' + [0, 1, 2, 3, 4].map(function (i) {
    var p = POS[i];
    return rij(p[0], st.v[i], etf, doel.e[i], p[1], '<button class="mini" data-koop="' + esc(p[0]) + '" data-naam="' + esc(p[0] + ' ETF') + '" data-groep="' + i + '">Bijgekocht</button>');
  }).join('') + '</div>';
}
function sectoren() {
  if (!st || !st.s) { el('sectoren').innerHTML = leeg('Vul je bedragen in om te zien welke sectoren vol zitten. Tot dan blijven ze uit het voorstel.', true); return; }
  el('sectoren').innerHTML = '<div class="card rows">' + Object.keys(MAXIMUM).map(function (n) {
    var d = sectorDeel(n) || 0, max = MAXIMUM[n], vol = d >= max;
    return '<div class="row"><b>' + n + '</b><b class="r">' + pct(d) + '</b><span>maximum ' + max + '%</span><span class="r">' + (vol ? 'vol' : 'doet mee') + '</span>' +
      '<div class="cap" style="--c:var(--' + (vol ? 'stop' : 'go') + ')"><i style="width:' + Math.min(100, d * 2) + '%"></i><u style="left:' + Math.min(100, max * 2) + '%"></u></div></div>';
  }).join('') + '</div>';
}
function mijn() {
  if (!st) { el('mijn').innerHTML = leeg('Open je persoonlijke link of vul je aandelen in.', true); return; }
  var lijst = (st.h || []).concat(st.log.map(function (r) { return r.t; })).filter(function (t, i, a) { return t !== 'VWCE' && t !== 'Bitcoin' && !POS.some(function (p) { return p[0] === t; }) && a.indexOf(t) === i; });
  if (!lijst.length) { el('mijn').innerHTML = leeg('Nog geen aandelen ingevuld.', true); return; }
  el('mijn').innerHTML = lijst.map(function (t) {
    var x = D.fund[t] || {naam: t, score: null, cijfers: []};
    var cls = x.score === null ? 'none' : x.score >= 60 ? 'go' : x.score >= 40 ? 'wait' : 'stop';
    return '<article class="card"><div class="head"><div class="who"><h3>' + esc(x.naam) + '</h3><p class="meta">' + esc(t) + '</p>' +
      light(cls, {go: 'Sterk', wait: 'Gemiddeld', stop: 'Zwak', none: 'Te weinig cijfers'}[cls]) + '</div>' +
      (x.score === null ? '' : '<div class="dial ' + cls + '" style="--v:' + x.score + '" role="img" aria-label="Score ' + x.score + ' van 100"><b>' + x.score + '</b></div>') + '</div>' +
      (x.cijfers.length ? '<details><summary>Cijfers</summary>' + facts(x.cijfers) + '</details>' : '') + '</article>';
  }).join('');
}
function log() {
  if (!st || !st.log.length) { el('log').innerHTML = leeg('Nog niets. Tik bij een voorstel op Gekocht.'); return; }
  el('log').innerHTML = '<div class="card rows">' + st.log.map(function (r, i) {
    return '<div class="row"><b>' + esc(r.n || r.t) + '</b><b class="r">' + EUR.format(r.b) + '</b><span>' + esc(r.d || '') + '</span><span class="r"><button data-wis="' + i + '" aria-label="Wis aankoop ' + esc(r.n || r.t) + '">Wis</button></span></div>';
  }).reverse().join('') + '</div>';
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
      nieuws(k.nieuws) + '</article>';
  }).join('');
}
function zone(input) {
  var k = D.handel[input.dataset.zone], v = getal(input.value), o = input.parentNode.nextElementSibling, r;
  if (isNaN(v)) r = ['none', ''];
  else if (v > k.smaP) r = ['stop', 'Signaal weg: boven het 5-daags gemiddelde'];
  else if (v > 0.5) r = ['wait', 'Niet najagen'];
  else if (v >= -k.atr) r = ['go', 'Binnen de instapzone'];
  else r = ['stop', 'Forse daling: eerst nieuws lezen'];
  o.className = 'verdict ' + r[0];
  o.textContent = r[1];
}

function toon() { balans(); wereld(); btc(); voorstel(); verdeling(); sectoren(); mijn(); log(); }

/* tabbladen */
function kies(naam) {
  document.body.dataset.tab = naam;
  ['inleg', 'portefeuille', 'handel'].forEach(function (n) { el('tab-' + n).hidden = n !== naam; });
  document.querySelectorAll('[data-tab]').forEach(function (b) { b.setAttribute('aria-selected', b.dataset.tab === naam); });
  try { sessionStorage.setItem('tab', naam); } catch (e) {}
}

var melding;
function toast(t) { var x = el('toast'); x.textContent = t; x.hidden = false; clearTimeout(melding); melding = setTimeout(function () { x.hidden = true; }, 3000); }

/* vensters */
var keuze = null;
function open_(d) { if (d.showModal) d.showModal(); else d.setAttribute('open', ''); }
function sluit(d) { if (d.close) d.close(); else d.removeAttribute('open'); }
var VELDEN = [['v0', 'ETF breed gespreid'], ['v1', 'ETF defensie'], ['v2', 'ETF halfgeleiders'], ['v3', 'ETF AI en big data'], ['v4', 'ETF goud'], ['v5', 'Losse aandelen'], ['v6', 'Crypto'],
  ['s0', 'Aandelen in technologie'], ['s1', 'Aandelen in defensie'], ['s2', 'Aandelen in financieel']];
var DOELVELDEN = [['h0', 'ETF\'s (% van totaal)'], ['h1', 'Aandelen (% van totaal)'], ['h2', 'Crypto (% van totaal)'],
  ['e0', 'Breed gespreid (% van ETF\'s)'], ['e1', 'Defensie (% van ETF\'s)'], ['e2', 'Halfgeleiders (% van ETF\'s)'], ['e3', 'AI en big data (% van ETF\'s)'], ['e4', 'Goud (% van ETF\'s)']];
var modus = 'bedragen';
function veld(f, waarde) { return '<label for="' + f[0] + '">' + f[1] + '</label><input id="' + f[0] + '" inputmode="decimal" autocomplete="off" value="' + waarde + '">'; }
function bewerk(welk) {
  modus = welk || 'bedragen';
  var d = doelen();
  el('bewerk').querySelector('h3').textContent = modus === 'doelen' ? 'Mijn doelen' : 'Mijn bedragen';
  el('bewerk').querySelector('.meta').textContent = modus === 'doelen' ? 'De hoofdverdeling en de ETF-thema\'s tellen elk op tot 100.' : 'Alleen op dit toestel opgeslagen. Hele euro\'s.';
  if (modus === 'doelen') el('velden').innerHTML = DOELVELDEN.map(function (f) { return veld(f, d[f[0][0]][+f[0][1]]); }).join('');
  else el('velden').innerHTML = VELDEN.map(function (f) {
    var i = +f[0][1], w = '';
    if (st && f[0][0] === 'v') w = Math.round(st.v[i]);
    if (st && f[0][0] === 's' && st.s) w = Math.round(st.s[i] + nieuwGekocht(Object.keys(MAXIMUM)[i]));
    return veld(f, w);
  }).join('') + '<label for="vh">Mijn aandelen (symbolen met komma)</label><input id="vh" autocomplete="off" autocapitalize="characters" value="' + esc(((st && st.h) || []).join(', ')) + '">';
  el('bewerk-fout').textContent = '';
  open_(el('bewerk'));
}
el('bewerk').querySelector('form').addEventListener('submit', function (ev) {
  ev.preventDefault();
  var velden = modus === 'doelen' ? DOELVELDEN : VELDEN;
  var w = velden.map(function (f) { var s = el(f[0]).value.trim(); return s === '' ? 0 : getal(s); });
  var fout = function (t) { el('bewerk-fout').textContent = t; };
  if (w.some(function (x) { return !(x >= 0); })) return fout('Gebruik alleen getallen van 0 of hoger.');
  if (modus === 'doelen') {
    var h = w.slice(0, 3), e = w.slice(3);
    if (Math.abs(som(h) - 100) > .01) return fout('De hoofdverdeling is samen ' + som(h) + ', dat moet 100 zijn.');
    if (Math.abs(som(e) - 100) > .01) return fout('De ETF-thema\'s zijn samen ' + som(e) + ', dat moet 100 zijn.');
    st.doel = {h: h, e: e};
  } else {
    var v = w.slice(0, 7), s = w.slice(7);
    if (!som(v)) return fout('Vul minstens één bedrag in.');
    if (som(s) > v[5]) return fout('De sectoren samen zijn hoger dan je losse aandelen.');
    // De nieuwe bedragen bevatten eerdere aankopen al; wissen verandert ze dan niet meer.
    if (st) st.log.forEach(function (r) { r.vast = true; });
    st = {start: st && st.start, v: v, s: s, sBewerkt: true, doel: st && st.doel, log: st ? st.log : [], h: el('vh').value.toUpperCase().split(/[,\s]+/).filter(Boolean)};
  }
  bewaar(); sluit(el('bewerk')); toon(); toast(modus === 'doelen' ? 'Doelen opgeslagen' : 'Bedragen opgeslagen');
});
el('koop').querySelector('form').addEventListener('submit', function (ev) {
  ev.preventDefault();
  var b = getal(el('bedrag').value);
  if (!(b > 0)) { el('koop-fout').textContent = 'Vul een bedrag boven 0 in, bijvoorbeeld 150.'; return; }
  var i = +keuze.groep;
  st.v[i] += b;
  st.log.push({t: keuze.koop, n: keuze.naam, b: b, i: i, s: keuze.sector, d: new Date().toLocaleDateString('nl-NL')});
  bewaar(); sluit(el('koop')); toon(); toast('Gekocht: ' + keuze.naam + ', ' + EUR.format(b));
});

document.addEventListener('click', function (ev) {
  var b = ev.target.closest('button');
  if (!b) return;
  if (b.dataset.tab) { kies(b.dataset.tab); window.scrollTo(0, 0); }
  else if (b.dataset.koop) {
    if (!st) { bewerk(); return; }
    keuze = b.dataset;
    el('koop-titel').textContent = keuze.naam;
    el('bedrag').value = ''; el('koop-fout').textContent = '';
    open_(el('koop'));
  }
  else if (b.dataset.chip) { el('bedrag').value = b.dataset.chip; el('koop-fout').textContent = ''; }
  else if (b.hasAttribute('data-sluit')) sluit(b.closest('dialog'));
  else if (b.hasAttribute('data-bewerk')) bewerk();
  else if (b.hasAttribute('data-doelen')) bewerk('doelen');
  else if (b.dataset.wis !== undefined) {
    var r = st.log.splice(+b.dataset.wis, 1)[0];
    if (!r.vast) st.v[r.i] = Math.max(0, st.v[r.i] - r.b);
    bewaar(); toon(); toast('Aankoop gewist');
  }
  else if (b.dataset.teken) {
    var i = el(b.dataset.teken), s = i.value.trim();
    i.value = s.charAt(0) === '-' ? s.slice(1) : '-' + s.replace(/^\+/, '');
    zone(i); i.focus();
  }
});
document.addEventListener('input', function (ev) { if (ev.target.dataset.zone !== undefined) zone(ev.target); });
window.addEventListener('hashchange', function () { leesLink(); toon(); });

/* datum en waarschuwingen */
var nu = new Date(), iso = nu.getFullYear() + '-' + ('0' + (nu.getMonth() + 1)).slice(-2) + '-' + ('0' + nu.getDate()).slice(-2);
el('datum').textContent = 'Bijgewerkt ' + D.dag;
var banners = D.meldingen.slice();
if (iso > D.iso && nu.getDay() % 6 && nu.getHours() >= 9) banners.unshift('Deze lijst is van ' + D.dag + '. Controleer onder Actions op GitHub of de run van vandaag is gelukt.');
el('banners').innerHTML = banners.map(function (m) { return '<p class="banner">' + esc(m) + '</p>'; }).join('');
el('voet').textContent = 'Niet meegenomen: ' + (D.gemist.join(', ') || 'geen') + '. Koersen van Yahoo Finance. Scores zijn eigen vuistregels, geen persoonlijk advies.';

leesLink();
toon();
handel();
var start = 'inleg';
try { start = sessionStorage.getItem('tab') || start; } catch (e) {}
kies(el('tab-' + start) ? start : 'inleg');
})();
</script>
</body>
</html>
"""


def pagina(data, vandaag, haal_cijfers=cijferdatums, haal_nieuws=haal_nieuwsberichten, info=haal_info):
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

    gegevens = dict(dag=f"{vandaag:%d-%m-%Y}", iso=vandaag.isoformat(), meldingen=meldingen, gemist=gemist,
                    handel=handel, kandidaten=kandidaten, fund=fund, wereld=wereld,
                    btc=btc_signaal(data[BTC], vandaag) if BTC in data else None,
                    fundOk=any(f["score"] is not None for f in fund.values()))
    # "<" ontsnappen, zodat tekst van buiten nooit een script-tag kan sluiten.
    return SJABLOON.replace("__DATA__", json.dumps(gegevens).replace("<", "\\u003c"))


def main():
    import yfinance as yf

    alle = list(dict.fromkeys(EUROPA + VS + list(INDEX.values()) + [WERELD, BTC]))
    data = yf.download(alle, period="2y", group_by="ticker", auto_adjust=True, progress=False)
    beschikbaar = {t: data[t] for t in alle if t in data.columns.get_level_values(0)}
    vandaag = dt.datetime.now(ZoneInfo("Europe/Amsterdam")).date()
    uit = pagina(beschikbaar, vandaag)
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(uit, encoding="utf-8")


if __name__ == "__main__":
    main()
