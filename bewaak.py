"""Bewaakt aandelen die je vandaag kocht en stuurt een verkoopmelding via ntfy.

Je deelt een aankoop vanuit de app met je geheime kanaal NTFY_TOPIC ("KOOP ASML.AS 950,5 ASML").
De bewaking bevestigt dat op hetzelfde kanaal en stuurt daar later de verkoopmelding.
Er staat bewust niets over aankopen in het logboek: deze repo is openbaar.
"""
import datetime as dt
import json
import os
import re
import time
import urllib.request
from zoneinfo import ZoneInfo

import pandas as pd

import scanner as s

NL, NY = ZoneInfo("Europe/Amsterdam"), ZoneInfo("America/New_York")
SERVER = "https://ntfy.sh"
WACHT = 180  # seconden tussen twee controles


def is_europa(t):
    return "." in t


def einde(t, dag):
    """Moment van de einde-dagmelding, ongeveer een halfuur voor het slot."""
    if is_europa(t):
        half = (dag.month, dag.day) in ((12, 24), (12, 31)) or (t.endswith(".DE") and (dag.month, dag.day) == (12, 30))
        u, m = (13, 30) if half else (16, 25) if t.endswith(".CO") else (16, 55)
        return dt.datetime(dag.year, dag.month, dag.day, u, m, tzinfo=NL)
    na_thanksgiving = dag.month == 11 and dag.weekday() == 4 and 23 <= dag.day <= 29
    half = na_thanksgiving or (dag.month, dag.day) in ((12, 24), (7, 3))
    u, m = (12, 25) if half else (15, 25)
    return dt.datetime(dag.year, dag.month, dag.day, u, m, tzinfo=NY)


def grenzen(dagen, koop):
    """(winstgrens, verliesgrens) in noteringsmunt, uit slotkoersen tot en met gisteren."""
    a = s.analyse(dagen)
    if a is None:
        return None
    sma5 = float(a["koers"]) * (1 + float(a["naar_sma5"]) / 100)
    return (sma5 if sma5 > koop else None), koop * (1 - float(a["atr"]) / 100)


def oordeel(koop, winst, verlies, bars, sinds, nu, slot):
    """(reden, koers) of None. Raakt een kwartier beide grenzen, dan telt verlies."""
    na = bars[bars.index >= sinds]
    for _, b in na.iterrows():
        if b["Low"] <= verlies:
            return "verlies", verlies
        if winst and b["High"] >= winst:
            return "winst", winst
    if nu >= slot and len(bars):
        return "einde", float(bars["Close"].iloc[-1])
    return None


def tekst(naam, reden, koop, koers):
    kop = {"winst": "winstgrens geraakt", "verlies": "verliesgrens geraakt", "einde": "einde handelsdag"}[reden]
    pct = f"{(koers / koop - 1) * 100:+.1f}%".replace(".", ",")
    return f"Verkoopsignaal {naam}", f"{naam}: {kop}, ongeveer {pct} sinds je aankoop, voor kosten. Controleer de koers bij DEGIRO."


def lees(kanaal):
    with urllib.request.urlopen(f"{SERVER}/{kanaal}/json?poll=1&since=12h", timeout=30) as r:
        return [json.loads(x) for x in r.read().decode().splitlines() if x.strip()]


def stuur(kanaal, titel, bericht, tags, prioriteit=5):
    data = json.dumps(dict(topic=kanaal, title=titel, message=bericht, priority=prioriteit, tags=tags)).encode()
    with urllib.request.urlopen(urllib.request.Request(SERVER, data=data), timeout=30) as r:
        r.read()


REGEL = re.compile(r"(KOOP|VERKOOP|TEST)(?: ([A-Z0-9.\-]{1,15}))?(?: (\d{1,9}(?:[.,]\d{1,10})?))?(?: (.{1,60}))?", re.S)


def opdrachten(berichten, dag):
    """(wat, symbool, prijs, naam, tijd, id) van vandaag. Invoer van buiten: streng controleren."""
    for b in berichten:
        m = REGEL.fullmatch(str(b.get("message", "")).strip()) if b.get("event") == "message" else None
        if not m or b.get("tags"):
            continue
        tijd = dt.datetime.fromtimestamp(b["time"], dt.timezone.utc)
        if tijd.astimezone(NL).date() == dag:
            wat, t, p, naam = m.groups()
            yield wat, t, float((p or "0").replace(",", ".")), naam or t, tijd, b["id"]


def open_posities(berichten, gemeld, dag):
    """Aankopen van vandaag die niet verkocht of al gemeld zijn."""
    uit = {}
    for wat, t, p, naam, tijd, id_ in opdrachten(berichten, dag):
        if wat == "VERKOOP":
            uit.pop(t, None)
        elif wat == "KOOP" and t and p > 0:
            uit[t] = dict(p=p, tijd=tijd, id=id_, naam=naam)
    return {t: k for t, k in uit.items() if k["id"] not in gemeld}


def ronde(kanaal, dag, nu):
    import yfinance as yf

    berichten = lees(kanaal)
    gemeld = {tag for b in berichten for tag in b.get("tags", [])}
    posities = open_posities(berichten, gemeld, dag)
    for wat, t, p, naam, _, id_ in opdrachten(berichten, dag):
        if "ok-" + id_ in gemeld:
            continue
        if wat == "TEST":
            stuur(kanaal, "Bewaking werkt", "De bewaking leest je kanaal en kan je meldingen sturen.", ["ok-" + id_], 3)
        elif wat == "KOOP" and t in posities and posities[t]["id"] == id_:
            stuur(kanaal, f"Bewaking gestart: {naam}", f"Aankoopprijs {p:.2f} euro. Je krijgt vandaag bericht als je zou moeten verkopen.".replace(".", ",", 1), ["ok-" + id_], 3)
    for t, k in posities.items():
        dagen = yf.Ticker(t).history(period="2y", auto_adjust=False)
        dagen = dagen[[d.date() < dag for d in dagen.index]]
        bars = yf.Ticker(t).history(period="1d", interval="5m", auto_adjust=False)
        if bars.empty or bars.index[-1].tz_convert(NL).date() != dag:
            continue
        munt = s.MUNT_PER_SYMBOOL.get(t) or (s.MUNT.get(t.rsplit(".", 1)[1]) if "." in t else "USD")
        koop = k["p"]
        if munt != "EUR":
            koop *= float(yf.Ticker(f"EUR{munt}=X").history(period="5d")["Close"].iloc[-1])
        if t.endswith(".L"):
            koop *= 100
        g = grenzen(dagen, koop)
        if g is None:
            continue
        r = oordeel(koop, g[0], g[1], bars, pd.Timestamp(k["tijd"]), nu, einde(t, dag))
        if r:
            titel, bericht = tekst(k["naam"], r[0], koop, r[1])
            stuur(kanaal, titel, bericht, [k["id"]])


def main():
    kanaal = os.environ.get("NTFY_TOPIC", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,60}", kanaal):
        print("NTFY_TOPIC ontbreekt; bewaking staat uit.")
        return
    gelukt = False
    begin, dag = time.time(), dt.datetime.now(NL).date()
    while time.time() - begin < 345 * 60:
        nu = dt.datetime.now(NL)
        if nu.date() != dag or nu.time() > dt.time(22, 5):
            break
        try:
            ronde(kanaal, dag, nu)
        except Exception as e:  # een mislukte ronde mag de bewaking niet stoppen
            print(f"{nu:%H:%M} ronde mislukt: {type(e).__name__} {getattr(e, 'code', '')}", flush=True)
        else:
            if not gelukt:
                print(f"{nu:%H:%M} verbinding met ntfy werkt", flush=True)
            gelukt = True
        time.sleep(WACHT)


if __name__ == "__main__":
    main()
