import subprocess, secrets
from playwright.sync_api import sync_playwright as P
t="diag-"+secrets.token_hex(12)
for o in (None,"https://charlesjacques85.github.io","https://example.com"):
    a=["curl","-s","-i","-m","20","-d","x","https://ntfy.sh/"+t]
    if o: a+=["-H","Origin: "+o,"-H","Referer: "+o+"/"]
    r=subprocess.run(a,capture_output=True,text=True).stdout
    print("CURL",o,"|"," ; ".join(l for l in r.split("\n") if l.lower().startswith(("http/","access-control","server","{"))).replace(t,"T")[:400],flush=True)
with P() as p:
    b=p.chromium.launch(channel="chrome")
    g=b.new_context(**p.devices["Pixel 7"]).new_page()
    g.on("console",lambda m:print("CONSOLE",m.type,m.text[:300]))
    g.on("requestfailed",lambda r:print("FAILED",r.method,r.url[:22],r.failure) if "ntfy" in r.url else None)
    g.on("response",lambda r:print("RESP",r.request.method,r.status,r.url[:22],{k:v for k,v in r.headers.items() if "access" in k or k=="server"}) if "ntfy" in r.url else None)
    r=g.goto("https://charlesjacques85.github.io/dagscanner/"); print("PAGE",r.status,{k:v for k,v in r.headers.items() if "security" in k or "policy" in k})
    g.click("button[data-tab=handel]"); g.click("[data-ntfy=maak]"); g.click("[data-ntfy=test]"); g.wait_for_timeout(6000)
    print("TOAST",g.text_content("#toast")); b.close()
