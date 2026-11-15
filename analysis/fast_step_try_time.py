"""Where one try's wall time goes, from its captured requests: model time (response.created -> record utc), tool time
(record utc -> next request's created), time before the first request and after the last."""
import gzip, json, glob, os, re, sys, random, statistics as st
from multiprocessing import Pool
R=os.environ.get("TRIES", "runs/rl/e4b_m2_box/run/tries")   # a run's tries folder
def one(d):
    try:
        led=json.loads(open(d+"/ledger.jsonl").readline()); rows=json.load(open(d+"/rows.json"))
        if rows.get("exclude"): return None
        m=re.search(r"^START \S+ ([0-9.]+)", open(d+"/run.log").read(), re.M); start=float(m.group(1))
        recs=[]
        for l in gzip.open(d+"/requests.jsonl.gz","rt"):
            r=json.loads(l)
            if r.get("status")!=200: continue
            u=r["response"]["usage"]; recs.append((r["response"]["created"], r["utc"], u["completion_tokens"], u["prompt_tokens"], r.get("upstream")))
        if not recs: return None
        recs.sort()
        model=sum(max(0.0,b-a-0.5) for a,b,_,_,_ in recs)       # created is floored to the second: take 0.5 s off
        tool=sum(max(0.0,recs[i+1][0]+0.5-recs[i][1]) for i in range(len(recs)-1))
        return dict(wall=led["wall_seconds"], n=len(recs), model=model, tool=tool, before=recs[0][0]-start,
                    after=start+led["wall_seconds"]-recs[-1][1], out=sum(r[2] for r in recs), prompt=sum(r[3] for r in recs),
                    up=recs[0][4], t0=recs[0][0], t1=recs[-1][1], step=d.split("/")[-2])
    except Exception as e:
        return None
if __name__=="__main__":
    random.seed(0); steps=sys.argv[1].split(","); per=int(sys.argv[2])
    ds=[]
    for s in steps:
        x=sorted(glob.glob(f"{R}/step_{int(s):04d}/*")); random.shuffle(x); ds+=x[:per]
    with Pool(10) as p: out=[o for o in p.map(one, ds, chunksize=4) if o]
    json.dump(out, open(sys.argv[3],"w"))
    f=lambda k: st.mean(o[k] for o in out)
    print("tries", len(out), "of", len(ds))
    print("per try: wall %.0f s = before first request %.0f + model %.0f + tools %.0f + after last reply %.0f (sum %.0f)"%(f("wall"),f("before"),f("model"),f("tool"),f("after"),f("before")+f("model")+f("tool")+f("after")))
    print("requests/try %.1f  output tok/try %.0f  prompt tok/try (summed over requests) %.0f"%(f("n"),f("out"),f("prompt")))
    print("stream speed: %.0f output tok/s while a request runs; model share of wall %.0f%%"%(sum(o["out"] for o in out)/sum(o["model"] for o in out), 100*f("model")/f("wall")))
    print("tool gap per call %.1f s"%(sum(o["tool"] for o in out)/sum(o["n"]-1 for o in out)))
    for s in steps:
        x=[o for o in out if o["step"]==f"step_{int(s):04d}"]
        if x: print(" step",s,"n",len(x),"wall %.0f before %.0f model %.0f tool %.0f after %.0f  tok/s %.0f"%tuple([st.mean(o[k] for o in x) for k in("wall","before","model","tool","after")]+[sum(o["out"] for o in x)/sum(o["model"] for o in x)]))
