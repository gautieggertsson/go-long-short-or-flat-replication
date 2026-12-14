import sys; sys.argv=['x']; exec(open('exact.py').read().split("if __name__")[0])
b=mp.mpf('0.95')
for rho in ('0','0.25','0.5','0.75','1'):
    r=mp.mpf(rho); pct=mp.mpf('0.05')/(1+b*r)
    out=run('0.95',rho,pct=str(pct))
    print(rho, 'sigma/T0=%.4f'%float(pct), 'lead %.5f exact %.5f'%(out['lead'],out['m0']), 'k/b=%.4f'%float((2-(1-b)*r)/(1+b*r)))
