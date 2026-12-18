import itertools as it, numpy as np, functools as ft,collections as co
p=np.array(sorted(set(t for x in [(-2,0,0,2),(-1,-1,1,1),(-1,-1,-1,3)] for t in it.permutations(x))))
u=np.array([t for t in it.product([0,1],repeat=4) if sum(t)<=2])
assert sum(np.linalg.matrix_rank(u[list(c)])==4 for c in it.combinations(range(len(u)),4))==141
turn=[x for x in it.combinations(list(it.product([0,1],repeat=4)),2) if all(sum(a)<=2 for a in zip(*x)) and np.all(np.sum(x,axis=0)>=1) and max(co.Counter(zip(*x)).values())<=2]
print('turn designs',len(turn))
d=-np.diff(p[:,[1,0,3,2]])
assert co.Counter(co.Counter(map(tuple,np.sign(d))).values())=={1:14,2:4}
assert len(set(map(tuple,np.sign(np.c_[d,d[:,0]+d[:,1],d[:,1]+d[:,2]]))))==22
X=np.sign(p[:,[1,3,3,1]]-p[:,[0,0,2,2]])
assert [len(set(map(tuple,np.delete(X,i,1)))) for i in range(4)]==[18]*4
@ft.cache
def solve(G):
 if len(G)<2:return 0,0
 costs=[]
 for j in range(4):
  cells=[tuple(i for i in G if X[i,j]==a) for a in [-1,0,1]]
  if G in cells:continue
  depths,sums=zip(*(solve(g) for g in cells))
  costs.append((1+max(depths),len(G)+sum(sums)))
 return tuple(map(min,zip(*costs)))
assert solve(tuple(range(22)))==(4,67)
assert len(turn)==27
print("22 placements, 141 full-rank designs, minimum worst depth 4, depth sum 67")
