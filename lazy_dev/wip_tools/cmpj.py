import json,sys
D=json.load(open("/w/base.json")); a,b=(json.load(open(f)) for f in sys.argv[1:3])
for k in ("l4","l8","l16"):
    c=[q for q in b if k in b[q] and k in a.get(q,{})]
    print(k,round(sum(a[q][k][0] for q in c)),round(sum(b[q][k][0] for q in c)),len(c),"| most changed:"," ".join(f"q{q} {a[q][k][0]:.0f}/{b[q][k][0]:.0f}" for q in sorted(c,key=lambda q:b[q][k][0]-a[q][k][0])[:12]),"| worse:"," ".join(f"q{q} {a[q][k][0]:.0f}/{b[q][k][0]:.0f}" for q in sorted(c,key=lambda q:a[q][k][0]-b[q][k][0])[:8]))
print("16 above 8:"," ".join(f"q{q} {b[q]['l8'][0]:.0f}/{b[q]['l16'][0]:.0f}" for q in sorted(b,key=lambda q:b[q]['l8'][0]-b[q]['l16'][0])[:25] if 'l16' in b[q]))
print("lost to duck at 16:"," ".join(f"q{q} {b[q]['l16'][0]:.0f}/{D[q]["d16"][0]:.0f}" for q in sorted(b,key=lambda q:D[q]["d16"][0]-b[q]['l16'][0])[:30] if 'l16' in b[q]))
