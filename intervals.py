"""Direct floating-point check of the P5 inequalities from S48, S50 and S83."""
from math import exp
from pathlib import Path
from statistics import mean
import csv
def cell(m,C):
    l=(m-2.5)/1000;h=(m+3.5)/1000
    upper=exp(-3.018*l);lower=exp(-3.175*h);a=(upper+lower)/2
    v=1000*((upper-lower)/2+.005537*(m<200))+25*max(abs(l-.13),abs(h-.13))+2
    y=l-.14001-(C+.1)/1000;k=3.175;r=1/.2625
    Q=.98*(.925/.9)*6178.189*((1-exp(-k*y))/k-(exp(-k*y)-exp(-r*y))/(r-k)-(1-exp(-.16*r))/363)
    g=(22.218*.0899*Q-75.177-97.258)/2
    return (a,v,g)
def windows(start,stop,C,maxlen):
    t=[cell(i,C) for i in range(start,stop)]
    return [tuple(map(mean,zip(*t[i:i+n]))) for i in range(len(t)) for n in range(1,min(maxlen,len(t)-i)+1)]
for C,n,vals in [(3,60,[(150,139),(230,170)]),(0,1,[(176,158),(250,184)])]:
    coast=windows(3,137,C,n);service=windows(200,297,C,n)
    for first,(h,b) in zip([True,False],vals):
        e=[v-abs(b-a*h) for a,v,g in coast if (a>=.8)==first]+[min(b-a*h+v-g,3000+v-b+a*h) for a,v,g in service]
        print('collision',C,n,h,b,len(e),min(e))
        assert min(e)>0
data=Path(__file__).resolve().parent/'phase.csv'
for row in csv.DictReader(data.open()):
    d,o,C,m=[int(row[s]) for s in ('period','phase','lag_us','triples')]
    if C!=3000 and (d,m)!=(5,3):continue
    R=[j for j in range(3,137) if j%d==o];P=[i for i in range(200,297) if i%d==o]
    A,B,I=R[0],R[-1],P[-m]
    def cap(j,k,i):
        a,u,_=cell(j,C/1000);b,v,_=cell(k,C/1000);c,w,g=cell(i,C/1000)
        t=(b-c)/(a-b)
        return (g-w-v-t*(u+v))/(2*(1+t))
    F=[cap(A+j*d,B-j*d,I+j*d) for j in range(m)]
    assert abs(F[0]-float(row['cap']))<1e-8 and F[0]==min(F)
    p=max(0,F[0]);a,u,_=cell(A,C/1000);b,v,_=cell(B,C/1000)
    h=(u+v+2*p)/(a-b);q=a*h-u-p
    assert 0<h<1000
    for j in R+[i for i in P if i<=I]:
        a,u,g=cell(j,C/1000);z=q-a*h
        assert (abs(z)<=u+p+1e-9 if j<200 else g-u-p-1e-9<=z<=3000+u+p)
    if (d,o,C,m)==(5,1,3000,3):print('limiting triple',A,B,I,F,h,q)
print('Grid checks passed.')
