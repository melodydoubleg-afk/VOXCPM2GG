import turbo222_audio as audio
from turbo222_refined import plan,np
import copy
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import lil_matrix
def precise(lines,takes,total):
    first=plan(lines,takes,total)
    estimates=copy.deepcopy(takes)
    for t,(_,s) in zip(estimates,first):
        if s>1.02:t['seconds']+=.045
    schedule=plan(lines,estimates,total)
    def measure(pair):
        t,(_,speed)=pair
        y=audio.fit(audio.clean(sf.read(t['path'],dtype='float32')[0]),speed)
        lev=audio.rms(audio.frames(y),1)
        onset=float(np.flatnonzero(lev>max(.002,max(lev)*.035))[0]*.01)
        return len(y)/48000,onset
    with ThreadPoolExecutor(4) as p:measurements=list(p.map(measure,zip(takes,schedule)))
    n=len(lines)
    A=lil_matrix((3*n,4*n));lo=[];hi=[]
    for i,((d,onset),c) in enumerate(zip(measurements,lines)):
        j=4*i
        A[3*i,j:j+3]=[1,1,-1]
        lo.append(c['start']-onset);hi.append(lo[-1])
        A[3*i+1,j+2:j+4]=[1,-10]
        lo.append(-np.inf);hi.append(.148)
        A[3*i+2,j]=1
        if i<n-1:A[3*i+2,j+4]=-1
        lo.append(-np.inf);hi.append((0 if i<n-1 else total)-d-.0082)
    r=milp([1e-7,1.03,1,1.5]*n,integrality=[0,0,0,1]*n,bounds=Bounds([0]*4*n,[np.inf,.148,np.inf,1]*n),constraints=LinearConstraint(A.tocsr(),lo,hi))
    if not r.success:raise ValueError(r.message)
    print('Measured onset exceptions',sum(r.x[3::4]>.5))
    return [(at,s) for at,(_,s) in zip(r.x[::4],schedule)]
def activate():
    from turbo222_review_hooks import install
    from wife_names import normalize
    install(normalize)
    render=audio.render
    def measured(*args,**kwargs):
        previous=audio.plan
        try:
            audio.plan=precise
            return render(*args,**kwargs)
        finally:audio.plan=previous
    audio.render=measured

