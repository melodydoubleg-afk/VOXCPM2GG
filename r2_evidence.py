from r2_base import *
import numpy as np
V=np.load(w/'speaker_qc/voices.npy')
assert V.shape==(1050,192)
V=V[[x['id']-1 for x in lines]]
S=V@V.T
def evidence():
    for j,x in enumerate(lines):
        scores=defaultdict(list)
        for k in S[j].argsort()[::-1]:
            y=lines[k]
            if abs(y['start']-x['start'])<6 or y['duration']<.6:continue
            scores[y['character_name']].append(float(S[j,k]))
        ranks=sorted([(round(sum(v[:4])/4,3),k) for k,v in scores.items() if len(v)>=4],reverse=True)
        yield x,ranks[0][1],ranks[0][0],round(ranks[0][0]-ranks[1][0],3)
if __name__=='__main__':
    for x,k,s,m in evidence():
        if k!=x['character_name'] and s>.48 and m>.055:print(x['id'],x['character_name'],k,s,m,x['lrasd_face_id'],x['chinese'],x.get('v219_evidence','')[:35])
