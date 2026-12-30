import inspect
from plus_guard import schedule_fitted
def schedule(lines,takes,total,audio):
    # Keep the fill-constrained speed ceiling; distribute residual delay fairly across both sides.
    ns=dict(schedule_fitted.__globals__)
    source=inspect.getsource(schedule_fitted).replace('range(4):','range(6):').replace('step==3','step==5').replace('rhs.append(.134)','rhs.append(.144)').replace('for j in range(i-1 if at[i]>starts[i] else i,max(-1,i-5),-1):','''right=i
            while right+1<n and at[right+1]-at[right]-len(z[right])/sr<.035:right+=1
            for j in range(right-1,max(-1,i-7),-1):''')
    exec(source,ns)
    return ns['schedule_fitted'](lines,takes,total,audio)
