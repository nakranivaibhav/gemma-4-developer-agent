import json, glob, os, collections, statistics as st, sys
R="runs/rl/e4b_m2_box/run/tries"
print("qstep tries groups full mixed mixed% solved% excl% wall_s(mean/p50/p90) rows/try tok/try calls/try")
agg={}
for sd in sorted(glob.glob(R+"/step_*")):
    s=int(sd[-4:]); G=collections.defaultdict(list); wall=[]; rows=[]; tok=[]; calls=[]; ex=0; n=0
    for d in glob.glob(sd+"/*"):
        try: r=json.load(open(d+"/rows.json"))
        except Exception: continue
        n+=1
        g=os.path.basename(d).rsplit("_",2)[-2]
        if r.get("exclude"): ex+=1; G[g].append(None); continue
        G[g].append(r["reward"])
        rows.append(r["stats"]["rows"]); tok.append(r["stats"]["trained_tokens"]); calls.append(r.get("calls",0))
        try:
            l=json.loads(open(d+"/ledger.jsonl").readline()); wall.append(l["wall_seconds"])
        except Exception: pass
    if not n: continue
    full=[v for v in G.values() if len(v)>=8]
    kept=[[x for x in v if x is not None] for v in full]
    mixed=sum(1 for v in kept if v and 0<sum(1 for x in v if x==1.0)<len(v))
    sol=[x for v in G.values() for x in v if x is not None]
    w=sorted(wall)
    agg[s]=dict(n=n,groups=len(G),full=len(full),mixed=mixed,rows=sum(rows),tok=sum(tok),wall=sum(wall))
    print(s,n,len(G),len(full),mixed,round(100*mixed/max(1,len(full))),round(100*sum(1 for x in sol if x==1.0)/max(1,len(sol)),1),round(100*ex/n,1),"%d/%d/%d"%(st.mean(w),w[len(w)//2],w[int(len(w)*.9)]) if w else "-",round(st.mean(rows),1),round(st.mean(tok)),round(st.mean(calls),1))
json.dump(agg,open(sys.argv[1],"w"))
