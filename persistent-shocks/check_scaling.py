# Checks the persistence paragraph of Appendix B.6: the leading-order maturity (B-two-nominal-m) with
# sigma_hat^2 scaled by (2-(1-beta)rho)/(2(1+beta rho)) reproduces the leading-order column of pv_out.txt,
# where pv.py holds the present value of the shock, (1+beta rho) sigma, fixed. beta = 0.95.
b=0.95
m=lambda x:(1+b)*(1+x)/(3-b*b+(1-b*b)*x)
lead={0:1.02646,0.25:1.00748,0.5:0.99458,0.75:0.98525,1:0.97819}   # pv_out.txt
# sigma_hat^2 at rho = 0 from the rho = 0 row: invert m(x) = 1.02646
x0=(lead[0]*(3-b*b)-(1+b))/((1+b)-lead[0]*(1-b*b))
print('sigma_hat^2 at rho=0: %.5f'%x0)
for r,v in lead.items():
    f=(2-(1-b)*r)/(2*(1+b*r))
    print('rho=%.2f scale=%.4f formula m0=%.5f pv.py lead=%.5f diff=%.1e'%(r,f,m(x0*f),v,m(x0*f)-v))
