import csv,collections
from pathlib import Path
data=Path('work/data/model_b_v4')
truth=collections.defaultdict(list)
def cross(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return x*y/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))
for r in csv.DictReader((data/'objects.csv').open(encoding='utf-8-sig')):
    truth[r['image_id']].append((r['class_name'],list(map(int,[r[k] for k in ('xmin','ymin','xmax','ymax')]))))
ids=[i for i,v in truth.items() if any(cross(h,b)>=.1 for t,h in v if t=='helmet' for k,b in v if k=='vest')]
print(ids)
