import full_edges as f
import csv, torch, json, gc
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
with (f.SOURCE/"cohort.csv").open() as h:
 cohort={r['gene']:r for r in csv.DictReader(h) if r['gene'] in ['gene-cpb','gene-SF2']}
out={}
for g,an in [('gene-SF2',['gene-Hrb27C','gene-LOC123757527','gene-Dim1']),('gene-cpb',['gene-twf','gene-LOC123745541','gene-Arp1'])]:
 row=cohort[g]
 ad=f.TestComplement('crayfish',int(row['seed']),f.SOURCE/'models'/row['fold'],'cpu').load()
 ad.model.eval()
 i=ad.gene_index[g]
 assert i in ad.test_indices
 with torch.inference_mode():
  z=ad.model(ad.windows,ad.graph).reshape(-1)[i]
  y=float(z*ad.label_std+ad.label_mean)
  out[g]={'original':y,'saved':float(row['prediction']),'observed':float(row['observed']),'fold':row['fold']}
  for gf in an:
   out[g][gf]=f.check_one(ad,i,ad.gene_index[gf])
 del ad
 gc.collect()
print(json.dumps(out))
