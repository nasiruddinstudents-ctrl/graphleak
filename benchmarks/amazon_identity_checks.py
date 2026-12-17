import sys, numpy as np, scipy.io as sio, math
m=sio.loadmat(sys.argv[1]+"/Amazon.mat"); X=m["features"].toarray()
ok=lambda name,c: print(f"{'PASS' if c else 'FAIL'}  {name}")
cnt=X[:,2:7]; rat=X[:,7:12]
ok("cols 2-6 (counts of 1..5 stars) sum to col 0 (number of rated products)", np.allclose(cnt.sum(1), X[:,0]))
ok("cols 7-11 = cols 2-6 / col 0 (ratio of each star level)", np.allclose(rat, cnt/X[:,[0]], atol=1e-4))
ok("col 12 = ratio of 1+2 stars (negative)", np.allclose(X[:,12], rat[:,0]+rat[:,1], atol=1e-4))
ok("col 13 = ratio of 4+5 stars (positive)", np.allclose(X[:,13], rat[:,3]+rat[:,4], atol=1e-4))
ent=-(rat*np.log(rat+1e-5)).sum(1)
ok("col 14 = rating entropy (code formula)", np.allclose(X[:,14], ent, atol=1e-3))
stars=np.arange(1,6)
mx=np.array([stars[r>0].max() for r in cnt]); mn=np.array([stars[r>0].min() for r in cnt])
mean=(cnt*stars).sum(1)/X[:,0]
ok("col 16 = max rating", np.allclose(X[:,16], mx))
ok("col 17 = min rating", np.allclose(X[:,17], mn))
ok("col 18 = mean rating", np.allclose(X[:,18], mean, atol=1e-4))
def med(r):
    v=np.repeat(stars, r.astype(int)); return np.median(v)
ok("col 15 = median rating", np.allclose(X[:,15], np.array([med(r) for r in cnt])))
ok("col 22 (same-date flag) = 1 exactly when col 20 (day gap) = 0", np.array_equal(X[:,22]==1, X[:,20]==0))
ok("col 20 = day gap: integer days, max %.0f (~%.1f years)"%(X[:,20].max(), X[:,20].max()/365), np.allclose(X[:,20],np.round(X[:,20])))
ok("col 21 = time entropy by year: 0 when day gap = 0", np.all(X[X[:,20]==0,21]==0))
ok("col 24 = sentiment in {-1,0,1}", set(np.unique(X[:,24]))<= {-1,0,1})
ok("col 19 = min unhelpful votes: non-negative integer", np.all(X[:,19]>=0) and np.allclose(X[:,19],np.round(X[:,19])))
