"""Dagelijkse aandelenscanner: maakt site/index.html met een ranglijst."""
import datetime as dt
import functools
import html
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
# aandeel in de portefeuille onder het maximum zakt (zie MAXIMUM in het script).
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
# Extra zeldzame koopkans (vuistregels, niet getest)
GOUDBOL = "<span class=goud></span> <b>GOUD</b>"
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
    """(score 0-100 of None, tekst). Vuistregels; ontbrekende cijfers tellen niet mee."""
    def punten(v, slecht, goed):
        return max(0, min(1, (v - slecht) / (goed - slecht))) * 100

    delen, tekst = [], []
    for sleutel, label, slecht, goed, fmt in (
            ("forwardPE", "K/W verwacht", 30, 10, "{:.1f}"),
            ("returnOnEquity", "rendement eigen verm.", 0, 0.20, "{:.0%}"),
            ("profitMargins", "winstmarge", 0, 0.20, "{:.0%}"),
            ("revenueGrowth", "omzetgroei", 0, 0.15, "{:.0%}"),
            ("debtToEquity", "schuld/eigen verm.", 200, 0, "{:.0f}%")):
        v = (info or {}).get(sleutel)
        if not isinstance(v, (int, float)) or v != v:
            continue
        delen.append(0 if sleutel == "forwardPE" and v <= 0 else punten(v, slecht, goed))
        tekst.append(f"{label} {fmt.format(v)}")
    score = round(sum(delen) / len(delen)) if len(delen) >= 3 else None
    return score, " · ".join(tekst) or "geen cijfers"


@functools.lru_cache(maxsize=None)
def haal_info(ticker):
    try:
        import yfinance as yf

        return yf.Ticker(ticker).info
    except Exception:
        return {}


def buitenkans(a):
    """Stoplicht voor ETF en goud: flinke terugval (10% onder jaartop) en lage RSI(14)."""
    if not a:
        return "⚪", "geen actuele koers"
    raak = int(a["onder_top"] >= 10) + int(a["rsi14"] < 35)
    bol, tekst = [("🔴", "geen buitenkans"), ("🟠", "lichte kans"), (GOUDBOL, "extreem goede koopkans")][raak]
    return bol, (f"{tekst} · slot {a['koers']:.2f} ({a['datum']:%d-%m}) · "
                 f"{a['onder_top']:.0f}% onder jaartop · RSI(14) {a['rsi14']:.0f}")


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


def nieuwslinks(berichten):
    return "<br>".join(
        f"{d[8:10]}-{d[5:7]} <a href='{html.escape(u)}'>{html.escape(t)}</a>" for d, t, u in berichten
    ) or "Geen kop met de bedrijfsnaam gevonden, zoek zelf."


def kaart(t, a):
    if a["rsi"] >= 10:
        status = "⚪ Geen signaal, niet kopen"
    elif waarschuwing(a["nieuws"]):
        status = "🟠 Signaal, eerst nieuws lezen"
    elif a["rsi"] < 5:
        status = f"{GOUDBOL} · extreme dip in stijgende trend"
    else:
        status = "🟢 Kandidaat"
    invoer = (
        f"<p>Dagverandering bij opening (DEGIRO, %): <input type=number step=any inputmode=text "
        f"data-atr='{a['atr']:.2f}' data-sma='{a['naar_sma5']:.2f}'> <b></b></p>"
        if a["rsi"] < 10 else ""
    )
    return (f"<div class=k><b>{html.escape(t)}</b> · RSI(2) {a['rsi']:.0f}<br>{status}<br>"
            f"<small>Slot {a['koers']:.2f} ({a['datum']:%d-%m}) · SMA5 {a['naar_sma5']:+.1f}% · "
            f"ATR {a['atr']:.1f}% · cijfers: {a['cijfers']}</small>{invoer}"
            f"<small>{nieuwslinks(a['nieuws'])}</small></div>")


SCRIPT = r"""
var naam = ['Brede ETF\'s', 'Thema-ETF\'s', 'Losse aandelen', 'Goud', 'Bitcoin'];
var doel = ['60%', '25% samen', '', '10%', '5%'];
var MAXIMUM = {'Technologie': 20, 'Defensie': 8, 'Financieel': 15};  // % van portefeuille
var st = null;
try { st = JSON.parse(localStorage.getItem('pf')); } catch (e) {}
// Startbedragen komen uit het deel na # in de link en blijven op dit toestel.
var m = location.hash.match(/^#b=(\d+(?:,\d+){4})(?:&h=([A-Z0-9.,-]+))?(?:&s=(\d+,\d+,\d+))?$/);
if (m && (!st || st.start !== m[1])) st = {start: m[1], v: m[1].split(',').map(Number), log: []};
if (m && m[2]) st.h = m[2].split(',');
if (m && m[3]) st.s = m[3].split(',').map(Number);

function bewaar() { try { localStorage.setItem('pf', JSON.stringify(st)); } catch (e) {} }
function el(id) { return document.getElementById(id); }

function sectorDeel(naamSector) {
  var i = Object.keys(MAXIMUM).indexOf(naamSector);
  if (i < 0 || !st || !st.s) return null;
  var bij = st.log.reduce(function (n, r) { return n + (r.s === naamSector ? r.b : 0); }, 0);
  return 100 * (st.s[i] + bij) / st.v.reduce(function (a, b) { return a + b; }, 0);
}

function voorstel() {
  var lijst = JSON.parse(el('kandidaten').textContent);
  function inSector(sector) {
    return st ? st.log.reduce(function (n, r) { return n + (r.s === sector ? r.b : 0); }, 0) : 0;
  }
  // Eerst sectoren waarin je het minst bijkocht (balans), daarna het beste instapmoment.
  lijst.sort(function (a, b) { return (inSector(a.sector) - inSector(b.sector)) || (b.score - a.score); });
  // Volle sectoren vallen af tot ze onder het maximum zakken.
  lijst = lijst.filter(function (k) {
    var d = sectorDeel(k.sector);
    return !(k.sector in MAXIMUM) || (d !== null && d < MAXIMUM[k.sector]);
  });
  el('vol').innerHTML = Object.keys(MAXIMUM).map(function (n) {
    var d = sectorDeel(n);
    return d === null ? n + ': open je persoonlijke link' :
      n + ' ' + d.toFixed(1) + '% (max ' + MAXIMUM[n] + '%): ' + (d < MAXIMUM[n] ? 'doet mee' : 'vol, doet nog niet mee');
  }).join('<br>');
  var gehad = {}, top = lijst.filter(function (k) {
    if (gehad[k.sector]) return false;
    return (gehad[k.sector] = true);
  }).slice(0, 3);
  el('voorstel').innerHTML = top.map(function (k, n) {
    return '<div class=k><b>' + (n + 1) + '. ' + k.t + '</b> · ' + k.sector + '<br><small>' + (k.score >= 80 && k.instap >= 75 && k.fund >= 70 ? '<span class=goud></span> <b>GOUD</b> ·' : k.score >= 70 ? '\ud83d\udfe2' : k.score >= 55 ? '\ud83d\udfe0' : '\ud83d\udd34') + ' Totaal ' + k.score + '/100 (instap ' + k.instap + ', fundamenteel ' + k.fund + ')<br>' + k.cijfers + '<br>RSI(14) ' + k.rsi + ' · ' + k.top + '% onder jaartop · slot ' + k.koers + ' (' + k.datum + ')<br>' +
      (inSector(k.sector) ? 'In deze sector al &euro;' + inSector(k.sector) + ' bijgekocht' : 'Sector nog niet bijgekocht') +
      '<br>' + k.nieuws + '</small><br><button data-koop="' + k.t + '" data-sector="' + k.sector + '">Gekocht</button></div>';
  }).join('') || '<p>Vandaag geen aandeel met een goed instapmoment.</p>';
}

function mijnAandelen() {
  if (!st || !st.h) return;
  var f = JSON.parse(el('fund').textContent);
  var namen = st.h.concat(st.log.map(function (r) { return r.t; })).filter(function (t, i, a) {
    return t !== 'VWCE' && t !== 'Goud' && a.indexOf(t) === i;
  });
  el('mijn').innerHTML = namen.map(function (t) {
    var x = f[t] || [null, 'geen cijfers'];
    var oordeel = x[0] === null ? '\u26aa onvoldoende data' : x[0] >= 60 ? '\ud83d\udfe2 sterk' : x[0] >= 40 ? '\ud83d\udfe0 gemiddeld' : '\ud83d\udd34 zwak';
    return '<div class=k><b>' + t + '</b> · ' + oordeel + (x[0] === null ? '' : ' (' + x[0] + ')') + '<br><small>' + x[1] + '</small></div>';
  }).join('');
}

function toon() {
  voorstel();
  mijnAandelen();
  if (!st) return;
  var tot = st.v.reduce(function (a, b) { return a + b; }, 0);
  el('verdeling').innerHTML = '<table><tr><th>Onderdeel</th><th>Bedrag</th><th>Nu</th><th>Doel</th></tr>' +
    naam.map(function (n, i) {
      return '<tr><td>' + n + '</td><td>&euro;' + Math.round(st.v[i]) + '</td><td>' + (100 * st.v[i] / tot).toFixed(1) + '%</td><td>' + doel[i] + '</td></tr>';
    }).join('') + '</table><p>Totaal &euro;' + Math.round(tot) + '</p>' +
    (st.log.length ? '<button id=terug>Laatste aankoop wissen</button>' : '');
}

document.addEventListener('click', function (ev) {
  var t = ev.target.dataset.koop;
  if (t) {
    if (!st) { alert('Open eerst je persoonlijke link.'); return; }
    var antwoord = prompt('Voor hoeveel euro heb je ' + t + ' gekocht?');
    var b = parseFloat((antwoord || '').replace(',', '.'));
    if (!(b > 0)) return;
    var i = +(ev.target.dataset.groep || 2);
    st.v[i] += b; st.log.push({t: t, b: b, i: i, s: ev.target.dataset.sector});
  } else if (ev.target.id === 'terug') {
    var r = st.log.pop(); st.v[r.i] -= r.b;
  } else return;
  bewaar(); toon();
});

document.querySelectorAll('input[data-atr]').forEach(function (i) {
  i.addEventListener('input', function () {
    var v = parseFloat(i.value.replace(',', '.')), o = i.nextElementSibling;
    if (isNaN(v)) o.textContent = '';
    else if (v > +i.dataset.sma) o.textContent = '\u274c Signaal weg';
    else if (v > 0.5) o.textContent = '\ud83d\udfe0 Niet najagen';
    else if (v >= -i.dataset.atr) o.textContent = '\ud83d\udfe2 Binnen de zone';
    else o.textContent = '\ud83d\udd34 Eerst nieuws lezen';
  });
});
bewaar(); toon();
"""


def pagina(data, vandaag, haal_cijfers=cijferdatums, haal_nieuws=haal_nieuwsberichten, info=haal_info):
    rijen, gemist, meldingen, bruikbaar = [], [], [], 0

    def actueel(t):
        a = analyse(data[t][data[t].index.date < vandaag]) if t in data else None
        return a if a and (vandaag - a["datum"]).days <= 5 else None

    for markt, lijst in (("Europa", EUROPA), ("VS", VS)):
        index = actueel(INDEX[markt])
        if index is None:
            meldingen.append(f"{markt}: indexdata ontbreekt, marktfilter niet toegepast.")
        elif index["koers"] < index["sma200"]:
            meldingen.append(f"{markt}: index onder 200-daags gemiddelde, geen kandidaten.")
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

    top = []
    for t, a in sorted(rijen, key=lambda x: x[1]["rsi"]):
        if len(top) == 5:
            break
        datums = haal_cijfers(t)
        if datums and cijfers_binnenkort(datums, vandaag):
            continue
        a["cijfers"] = "niet binnenkort" if datums else "onbekend"
        a["nieuws"] = haal_nieuws(t)
        top.append((t, a))

    fund = {t: fundamenteel(info(t)) for t in dict.fromkeys(EUROPA + VS + EXTRA)}

    # Instapkandidaten: hele lijst, alleen ondervertegenwoordigde sectoren, stijgende trend.
    per_sector = {}
    for t, sector in SECTOR.items():
        a = actueel(t)
        kwaliteit = fund.get(t, (None, ""))[0]
        if a and a["koers"] > a["sma200"] and kwaliteit is not None and kwaliteit >= 40:
            totaal = round((instapscore(a) + kwaliteit) / 2)
            per_sector.setdefault(sector, []).append((totaal, t, a))
    kandidaten = []
    for sector, lijst in per_sector.items():
        for score, t, a in sorted(lijst, key=lambda x: x[0], reverse=True)[:3]:
            berichten = haal_nieuws(t)
            if not waarschuwing(berichten):
                kandidaten.append(dict(t=t, sector=sector, score=score, instap=instapscore(a),
                                       fund=fund[t][0], cijfers=fund[t][1], rsi=round(float(a["rsi14"])),
                                       top=round(float(a["onder_top"])), koers=f"{a['koers']:.2f}",
                                       datum=f"{a['datum']:%d-%m}", nieuws=nieuwslinks(berichten)))
    gegevens = json.dumps(kandidaten).replace("<", "\\u003c")
    fundjson = json.dumps(fund).replace("<", "\\u003c")
    wbol, wereld = buitenkans(actueel(WERELD))
    if wbol == "🔴":  # de wereld-ETF koop je ook zonder korting
        wbol, wereld = "⚪", wereld.replace("geen buitenkans", "geen korting, gewoon inleggen")
    return f"""<!doctype html><html lang=nl><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><meta name=robots content=noindex><title>Dagscanner</title>
<style>body{{font-family:system-ui;margin:16px;color-scheme:light dark}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:left;padding:8px 4px;border-bottom:1px solid #8884}}.k{{border:1px solid #8886;border-radius:8px;padding:10px;margin:8px 0}}
input{{width:5em;font-size:1em}}.goud{{display:inline-block;width:1em;height:1em;border-radius:50%;vertical-align:-.12em;background:radial-gradient(circle at 35% 30%,#fff3b0,#e6b422 55%,#a67c00)}}button{{font-size:1em;padding:6px 14px;margin-top:6px}}</style>
<h1>Dagscanner {vandaag:%d-%m-%Y}</h1>
<h2>Voorstel voor je inleg</h2>
<div class=k><b>{wbol} Beste voor de balans: wereld-ETF (VWCE)</b><br><small>{wereld}</small><br><button data-koop='VWCE' data-groep='0'>Gekocht</button></div>
<h3>Of een aandeel: beste 3 van vandaag</h3>
<p><small>Totaal = helft instapmoment, helft fundamenteel.</small></p>
<p><small>Sectoren met ruimte, in een stijgende trend, met een terugval. Technisch beoordeeld, plus vuistregels op waardering en kwaliteit.</small></p>
<div id=voorstel></div>
<p><small id=vol></small></p>
<h2>Mijn verdeling</h2><div id=verdeling><p>Open eenmalig je persoonlijke link.</p></div>
<h2>Mijn aandelen: fundamenteel</h2>
<p><small>Vuistregels, niet per sector gecorrigeerd. Minder zinvol voor verzekeraars en kredietverstrekkers.</small></p>
<div id=mijn><p>Open eenmalig je persoonlijke link.</p></div>
<h2>5 handelskandidaten</h2>
<p><small>Korte termijn (enkele dagen). Uitstap: slot boven SMA5. Niet getest op rendement.</small></p>
<p>{'<br>'.join(meldingen)}</p>
{''.join(kaart(t, a) for t, a in top) or '<p>Vandaag geen kandidaten.</p>'}
<p><small>Niet meegenomen: {', '.join(gemist) or 'geen'}<br>Geen persoonlijk advies.</small></p>
<script type=application/json id=fund>{fundjson}</script><script type=application/json id=kandidaten>{gegevens}</script><script>{SCRIPT}</script></html>"""


def main():
    import yfinance as yf

    alle = list(dict.fromkeys(EUROPA + VS + list(INDEX.values()) + [WERELD]))
    data = yf.download(alle, period="2y", group_by="ticker", auto_adjust=True, progress=False)
    beschikbaar = {t: data[t] for t in alle if t in data.columns.get_level_values(0)}
    vandaag = dt.datetime.now(ZoneInfo("Europe/Amsterdam")).date()
    uit = pagina(beschikbaar, vandaag)
    pathlib.Path("site").mkdir(exist_ok=True)
    pathlib.Path("site/index.html").write_text(uit, encoding="utf-8")


if __name__ == "__main__":
    main()
