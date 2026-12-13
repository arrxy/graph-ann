"""Live latency of the SIFT1M-trained MLPs on GIST1M (k=100) at matched recall: fixed-width test curve
(week 3, scaled to the run's fixed-width timing) interpolated at each rule's own recall. Native GIST1M models for
comparison. Run from the repo root; writes results/transfer_sift_gist/live_matched_recall.csv."""
import pandas as pd, numpy as np
pd.set_option('display.width',250)
RES='results'
src={'native':'results/week5_gist','xsift':'results/week5_gist_xsift','renorm':'results/week5_gist_xsift_renorm'}
out=[]
for v,p in src.items():
    GL=pd.read_csv(f'{p}/lean_latency_summary.csv'); GL=GL[GL.k==100]
    for (gr,tgt),d in GL.groupby(['graph','target']):
        fwl=d[d.method=='fixed_width'].iloc[0]
        c=pd.read_csv(f'{RES}/week3/gist_fixed_width_{gr}_test.csv').dropna(subset=['recall@100']).sort_values('L')
        i=int(np.argmin(np.abs(c.ndis.values-fwl.ndis_mean))); scale=fwl.latency_us_mean/(c.latency_ms.iloc[i]*1e3)
        rc=c['recall@100'].values
        for role in d.role.unique():
            if role=='fixed width': continue
            m=d[d.role==role].iloc[0]
            lat=np.exp(np.interp(m.recall,rc,np.log(c.latency_ms.values*1e3)))*scale
            nd=np.exp(np.interp(m.recall,rc,np.log(c.ndis.values)))
            out.append(dict(variant=v,graph=gr,target=tgt,role=role,L=m.get('L'),fw_rec=fwl.recall,rec=m.recall,us=m.latency_us_mean,speedup_cal=m.speedup_vs_fixed_width,matched=lat/m.latency_us_mean,matched_work=m.ndis_mean/nd))
o=pd.DataFrame(out)
print(o.round(3).sort_values(['role','target','graph','variant']).to_string(index=False))
o.to_csv('results/transfer_sift_gist/live_matched_recall.csv',index=False)
