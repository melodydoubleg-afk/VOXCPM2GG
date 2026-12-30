import getpass,json,time,urllib.request,urllib.error
from pathlib import Path
key=getpass.getpass("Paste new Gemini key (hidden) and press Enter for 3 short Google requests: ").strip()
if not key: raise SystemExit
with Path(__file__).with_suffix('.result.txt').open('w') as log:
    for model in ['gemini-3.5-flash-lite','gemini-3.5-flash','gemini-3.8-flash']:
        data={'contents':[{'parts':[{'text':'Reply only with the number that equals 17 plus 25.'}]}],'generationConfig':{'maxOutputTokens':128}}
        t=time.perf_counter()
        try:
            req=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent',json.dumps(data).encode(),{'x-goog-api-key':key,'Content-Type':'application/json'})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=45) as resp:r=json.load(resp)
            c=r['candidates'][0]
            answer=''.join(x.get('text','') for x in c.get('content',{}).get('parts',[]) if not x.get('thought'))
            status=('correct 42' if answer.strip()=='42' else 'not exact')+' '+c.get('finishReason','')+' tokens '+str(r.get('usageMetadata',{}).get('totalTokenCount'))
        except urllib.error.HTTPError as err:
            status='HTTP '+str(err.code)
            body=err.read().lower()
            for s in ['free_tier','paid_tier','billing','quota','api_key_invalid','permission_denied','overloaded']:
                if s.encode() in body:status+=' '+s
        except Exception as err:status=type(err).__name__
        line=f'{model} {time.perf_counter()-t:.3f}s {status}'
        print(line,flush=True)
        print(line,file=log,flush=True)
        if 'api_key_invalid' in status:break
    print('Finished',file=log)
