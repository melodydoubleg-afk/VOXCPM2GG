"""Offline Git guard. Inspect indexed bytes or every reachable commit and annotated tag.
Only print the risk category and object identifier, never the matched content.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys

LIMIT = 10 * 1024 * 1024
BLOCK = re.compile(
    r'(?i)(?:^|/)(?:\.env(?:\..*)?|\.ssh|\.venv|\.credentials|private|scratch|'
    r'KhmerDub_Output|models|references|voices|id_(?:rsa|ed25519).*|'
    r'[^/]*(?:secret|credential|token|api[_-]?key|oauth|service[_-]?account|keys)[^/]*\.(?:json|txt|ini|yaml|yml|env))'
    r'(?:/|$)|\.(?:pem|key|p12|pfx|dpapi|log|jsonl|bundle|wav|mp[34]|mkv|flac|zip|ckpt|safetensors|pt|onnx)$')
RULES = {
    'private profile path': rb'(?i)(?:[a-z]:[\\/]+users[\\/]+|/(?:Users|home)/)[^\\/ \r\n]+',
    'private key': rb'-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----',
    'provider token': rb'(?:AIza[\w-]{30,}|AQ\.[\w-]{35,}|gh[pousr]_[\w-]{20,}|github_pat_[\w-]{25,}|(?:sk-|hf_|glpat-|ya29\.|xox[bpars]-|GOCSPX-)[\w.-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16})',
    'bearer token': rb'(?i)(?:Bearer|Basic)\s+[\w./+=-]{16,}|eyJ[\w-]{8,}\.[\w-]{10,}\.[\w-]{6,}',
    'url credential': rb'(?i)(?:https?|postgres|mysql|redis|mongodb)://[^\s/]{1,80}:[^\s/]{2,100}@|[?&](?:api_?key|key|signature|access_token|password)=[\w-]{8,}',
    'inline secret': rb'''(?i)(?<![\w])(?:password|passwd|client_secret|access_token|api_key|apikey|private_key|secret|auth_token)["']?\s*[:=]\s*["'][^"'\r\n]{10,}["']''',
    'embedded media': rb'data:(?:audio|video|image)/[^;]{1,40};base64,[\w+/]{60,}',
}
def git(*args, data=None):
    return subprocess.check_output(['git','--no-replace-objects',*args], input=data)

def known_keys():
    values = [os.getenv(k,'') for k in ('GEMINI_API_KEY','GEMINI_API_KEYS','GOOGLE_API_KEY','GH_TOKEN','GITHUB_TOKEN')]
    file = Path('gemini_keys.json')
    if file.exists():
        doc=json.loads(file.read_text('utf-8-sig'))
        values.extend(doc if isinstance(doc,list) else doc.get('keys',[]))
    return {v.encode() for s in values if isinstance(s,str) for v in re.split(r'''[\s,;"'\[\]]+''',s) if len(v)>=12}

def findings(data,keys):
    for label,pattern in RULES.items():
        if re.search(pattern,data):
            yield label
    if any(key in data for key in keys):
        yield 'known local key'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--history', action='store_true',help='Scan every reachable version and tag')
    args=parser.parse_args()
    keys=known_keys()
    failures=set()
    ids=set()
    if args.history:
        revs=git('rev-list','--all').decode().split()
        ids.update(revs)
        ids.update(git('for-each-ref','--format=%(objectname)','refs/tags').decode().split())
        refs=git('for-each-ref','--format=%(refname)')
        failures.update(('ref',f) for f in findings(refs,keys))
    else:
        revs=[None]
    for rev in revs:
        entries=git('ls-tree','-rz',rev) if rev else git('ls-files','--stage','-z')
        for line in entries.split(b'\0'):
            if not line:continue
            info,path=line.split(b'\t',1)
            mode,middle,last=info.decode().split()
            oid=last if rev else middle
            ids.add(oid)
            if mode not in ('100644','100755') or BLOCK.search(path.decode('utf8','replace')):
                failures.add((oid,'restricted path or mode'))
            failures.update((oid,f) for f in findings(path,keys))
    counts=collections.Counter()
    child=subprocess.Popen(['git','--no-replace-objects','cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for oid in sorted(ids):
            child.stdin.write(oid.encode()+b'\n')
            child.stdin.flush()
            _,kind,size=child.stdout.readline().split()
            counts[kind.decode()]+=1
            remaining=int(size)
            if remaining>LIMIT:
                failures.add((oid,'over 10 MiB'))
                while remaining:
                    part=child.stdout.read(min(remaining,65536))
                    if not part:raise EOFError()
                    remaining-=len(part)
            else:
                data=child.stdout.read(remaining)
                if b'\0' in data:failures.add((oid,'binary content'))
                failures.update((oid,f) for f in findings(data,keys))
            if child.stdout.read(1)!=b'\n':raise EOFError()
    finally:
        child.stdin.close()
        child.stdout.close()
        if child.wait():raise RuntimeError('Git object scan failed')
    for oid,label in sorted(failures):print('Blocked',oid[:12],label)
    print('Scanned',dict(counts),'findings',len(failures))
    return int(bool(failures))
if __name__=='__main__':
    sys.exit(main())
