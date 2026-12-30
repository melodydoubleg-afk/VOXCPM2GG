from turbo222_audio import *

def retry(lines,root,total,solo=True):
    jobs=load_takes(root)
    scored=analyze(jobs)
    save(root.parent/"first_pass.json",scored)
    best=choose(lines,scored,total)
    try:
        positions=plan(lines,best,total)
    except ValueError:
        # A first pass can be infeasible. Regenerate before enforcing the final schedule.
        positions=[(c["start"],max(1,t["seconds"]/t["budget"])) for c,t in zip(lines,best)]
    retry_jobs=[]
    for c,t,(start,speed) in zip(lines,best,positions):
        if (not t["flags"] and speed<1.12 and abs(start-c["start"])<.14 and t["seconds"]<=t["budget"]*1.14):
            continue
        for take in (3,4):
            q=c.copy()
            if take==3:
                q["khmer_spoken"]=c["khmer_spoken"].rstrip('។!? ' )+"។"
            retry_jobs.append(request(q,root,take,Path(t["ref"]),solo))
    print("Retrying",len(retry_jobs),"alternate takes",flush=True)
    batch(retry_jobs,root,"retry",solo=solo)
    return retry_jobs

if __name__=="__main__":
    project=Path(sys.argv[1])
    retry(read(project/"edit.json")["lines"],project/"takes",300)
    score_project(project)
