import json,sys
a,b=(json.load(open(f)) for f in sys.argv[1:3])
for q in b:
    if q in a: print('q'+q,'  '.join(f'{k} {a[q][k][0]:.0f}/{b[q][k][0]:.0f} cpu {a[q][k][1]:.0f}/{b[q][k][1]:.0f}' for k in b[q]))
