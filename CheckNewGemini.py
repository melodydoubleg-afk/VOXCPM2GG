import getpass,json,urllib.request,urllib.error
from pathlib import Path
result=Path(__file__).with_suffix('.result.txt')
key=getpass.getpass("Paste the NEW Gemini key (hidden), then press Enter: ").strip()
if not key: raise SystemExit
try:
    req=urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",headers={"x-goog-api-key":key})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=25) as response:
        models=json.load(response).get("models",[])
    msg="Models request succeeded. Listed Gemini Flash models: "+", ".join(m["name"] for m in models if "flash" in m["name"] and "generateContent" in m.get("supportedGenerationMethods",[]))
except urllib.error.HTTPError as e:
    msg="Google returned HTTP "+str(e.code)
    try:
        reasons=[v.get("reason") for v in json.load(e)["error"]["details"]]
        msg+=" "+" ".join(r for r in reasons if r and r.replace("_","").isalpha() and r.isupper())
    except Exception: pass
except Exception as e: msg="Check failed: "+type(e).__name__
result.write_text(msg.replace(key,"[redacted]"),encoding="utf8")
print(result.read_text(encoding="utf8"))
