# Exact nonlinear solution of the three-period nominal model with s1 = s, s2 = rho*s (s = +-sigma, prob 1/2).
# Nested minimization of each government's loss, no first-order condition used (as in examples/two_state_example.py).
import mpmath as mp, sys, json
mp.mp.dps = 50
def newton(f, x0, h, tol, maxit=60):
    x=[mp.mpf(v) for v in x0]; n=len(x)
    for _ in range(maxit):
        f0=f(*x); fp=[];fm=[];g=[]; H=mp.zeros(n)
        for i in range(n):
            xp=list(x); xm=list(x); xp[i]+=h; xm[i]-=h
            fp.append(f(*xp)); fm.append(f(*xm)); g.append((fp[i]-fm[i])/(2*h)); H[i,i]=(fp[i]-2*f0+fm[i])/h**2
        for i in range(n):
            for j in range(i+1,n):
                xpp=list(x); xmm=list(x); xpp[i]+=h; xpp[j]+=h; xmm[i]-=h; xmm[j]-=h
                H[i,j]=H[j,i]=(f(*xpp)-fp[i]-fp[j]+2*f0-fm[i]-fm[j]+f(*xmm))/(2*h**2)
        st=mp.lu_solve(H,mp.matrix(g)); x=[x[i]-st[i] for i in range(n)]
        if max(abs(v) for v in st)<tol: return x,f(*x),H
    raise RuntimeError('no convergence')
class M:
    def __init__(s,beta,eta,Dm1,sig,rho):
        s.b,s.eta,s.Dm1,s.sig,s.rho=[mp.mpf(v) for v in (beta,eta,Dm1,sig,rho)]; s.g={}
    def p2(s,D1,sh):
        e=s.eta; r=s.rho
        (P,),F,_=newton(lambda P:(P-1)**2/2+e/2*(D1/P-r*sh)**2,[1+e*D1*(D1-r*sh)],mp.mpf('1e-16'),mp.mpf('1e-22'))
        return P,F
    def l1(s,P1,D1,S0,L0,sh):
        P2,F2=s.p2(D1,sh); q1=s.b/P2; T1=(S0+q1*L0)/P1-q1*D1
        return (P1-1)**2/2+s.eta/2*(T1-sh)**2+s.b*F2
    def per1(s,S0,L0,sh):
        b,e=s.b,s.eta; W=S0+b*L0; r=s.rho
        x0=s.g.get(sh) or (1+e*W*(W-(1+b*r)*sh)/(1+b),(W-(1-r)*sh)/(1+b))
        (P1,D1),F1,H=newton(lambda P,d:s.l1(P,d,S0,L0,sh),x0,mp.mpf('1e-16'),mp.mpf('1e-21'))
        s.g[sh]=(P1,D1); P2,_=s.p2(D1,sh); q1=b/P2; T1=(S0+q1*L0)/P1-q1*D1
        return dict(P1=P1,D1=D1,q1=q1,h1=1/P1,g1=s.eta*(T1-sh),F1=F1)
    def solve(s,P0,S0,L0):
        r={sh:s.per1(S0,L0,sh) for sh in (s.sig,-s.sig)}
        R=list(r.values())
        qS=s.b*(R[0]['h1']+R[1]['h1'])/2; qL=s.b*(R[0]['h1']*R[0]['q1']+R[1]['h1']*R[1]['q1'])/2
        T0=s.Dm1/P0-qS*S0-qL*L0
        return dict(r=r,qS=qS,qL=qL,T0=T0,loss=(P0-1)**2/2+s.eta/2*T0**2+s.b*(R[0]['F1']+R[1]['F1'])/2)
    def opt(s,x0):
        x,F,H=newton(lambda P,S,L:s.solve(P,S,L)['loss'],x0,mp.mpf('1e-9'),mp.mpf('1e-13'))
        return x,H
def mlead(b,rho,sv0):
    C=(1+b*rho)*(2-(1-b)*rho)/2; v=C*sv0
    return (1+b)*(1+v)/(3-b*b+(1-b*b)*v)
def run(beta,rho,eta='0.1',Dm1='0.5',pct='0.05'):
    b=mp.mpf(beta); D=mp.mpf(Dm1); e=mp.mpf(eta); T0=D/(1+b+b*b); sig=mp.mpf(pct)*T0
    m=M(b,e,D,sig,rho); sv0=sig**2/((1+b)**3*e*T0**4)
    ml=mlead(b,mp.mpf(rho),sv0); W=(1+b)*T0; L=(1+b)*W*(1+sv0)/2
    x,H=m.opt([1+e*D**2/(1+b+b*b),W-b*L,L])
    ev=mp.eig(H)[0]
    return dict(beta=beta,rho=rho,lead=float(ml),m0=float(x[2]/(x[1]+x[2])),S0=float(x[1]),L0=float(x[2]),eig=[float(mp.re(v)) for v in ev])
if __name__=='__main__':
    beta=sys.argv[1]; rho=sys.argv[2]
    print(json.dumps(run(beta,rho)))
