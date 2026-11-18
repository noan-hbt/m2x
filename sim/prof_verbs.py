import json,time,sys
sys.path.insert(0,'.')
import bench, m2x_sim
from collections import defaultdict
tm=defaultdict(float); cnt=defaultdict(int); st=defaultdict(lambda: defaultdict(int))
for seed in range(10):
    s=m2x_sim.Sim(seed); bench.setup(s)
    for _ in range(5):
        for l,a in zip(bench.LINES,bench.ASTS):
            t=time.perf_counter(); o=json.loads(s.run(a)); tm[l]+=time.perf_counter()-t; cnt[l]+=1; st[l][o['status']+':'+str(o['cause'])]+=1
for l in bench.LINES: print(f"{tm[l]/cnt[l]*1000:8.2f} ms  {l[:50]:50s} {dict(st[l])}")
