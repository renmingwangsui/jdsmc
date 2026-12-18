// Off-line plant for paired experiments. SI units. No estimator code.
#include <cmath>
#include <algorithm>
#include <array>
#include <iostream>
#include <iomanip>
using X=std::array<double,24>;
struct Plant{
 double k[4],mu,g[2],tau[2],lag[2],p[2],c[4],mode;
 static constexpr double m=14000,Iz=45007.886,U=.925*6864.655,R=.4;
 X rhs(const X&x,double t)const{
  X q{}; double v=x[0],w=x[1],r=x[2],ax=0,ay=0,mz=0;
  for(int j=0;j<4;++j){
   double L=j<2?1.956:-1.304,Y=j%2?-1:1;
   double u=v-Y*r,F=x[3+j],om=x[7+j],T=x[11+j],Tc=x[15+j];
   double N=m*(j<2?.20:.30)*9.80665+(j<2?1:-1)*x[19]/(2*3.26);
   double A=k[j]*(R*om/u-1),B=-.65*k[j]*(w+L*r)/u;
   double h=1/std::sqrt(1+(A*A+B*B)/(mu*mu*N*N));
   q[3+j]=(A*h-F)/.009;
   ax+=F; ay+=B*h; mz+=L*B*h-Y*F;
   double b=0;
   if(j<2){
    double z=(T-475.)/40.,pi=std::acos(-1.);
    double f;
    if(mode==0)f=.6+.4/(1+std::exp(z));
    else if(mode==3)f=.8-.4*std::atan(pi*z/4)/pi;
    else if(mode==4)f=.8-.2*z/std::hypot(2.,z);
    else std::abort();
    const double psi=mode==0?1/(1+std::exp(-z)):mode==3?.5+std::atan(pi*z/4)/pi:.5+z/(2*std::sqrt(4+z*z));
    if(!std::isfinite(f)||std::abs(1-.4*psi-f)>1e-14)std::abort();
    b=U*g[j]*(f+p[j])*(-std::expm1(-std::max(0.,t-lag[j])/tau[j]));
   }
   q[20+j]=om; q[7+j]=-R*(b+F)/4.48;
   double e=(T-Tc)/8;
   q[11+j]=(b*R*om/c[j]-(.005+.0002*v)*(T-300)-e)/.65;
   q[15+j]=e/3;
  }
  q[0]=ax/m+w*r; q[1]=ay/m-v*r; q[2]=mz/Iz;
  q[19]=(-ax-x[19])/.12;
  return q;
 }
};
X adv(const X&a,const X&b,double d){X x;for(int i=0;i<24;i++)x[i]=a[i]+b[i]*d;return x;}
int main(int argc,char**argv){
 int n=argc>1?std::stoi(argv[1]):10;
 if(n<2)return 1;
 double h=.005/n; Plant q{};
 while(std::cin>>q.mode){
  X x{};std::cin>>x[0]>>x[2]>>q.mu;
  for(auto &a:q.k)std::cin>>a;
  for(auto &a:q.g)std::cin>>a;
  for(auto &a:q.tau)std::cin>>a;
  for(auto &a:q.lag)std::cin>>a;
  for(auto &a:q.p)std::cin>>a;
  for(auto &a:q.c)std::cin>>a;
  for(int i=11;i<19;i++)std::cin>>x[i];
  if(!std::cin)return 2;
  for(int i=7;i<11;i++)x[i]=x[0]/.4;
  for(int j=0;j<=120*n;j++){
   if(j%n==0){
    const double rec[]={x[7],x[8],x[20],x[21]};
    std::cout.write(reinterpret_cast<const char*>(rec),sizeof(rec));
   }
   if(j==120*n)break;
   double t=j*h;
   auto a=q.rhs(x,t);auto b=q.rhs(adv(x,a,h/2),t+h/2);
   auto c=q.rhs(adv(x,b,h/2),t+h/2);auto d=q.rhs(adv(x,c,h),t+h);
   for(int i=0;i<24;i++)x[i]+=h*(a[i]+2*b[i]+2*c[i]+d[i])/6;
   if(!(x[0]>10 && x[7]>0 && x[8]>0 && std::abs(x[2])<1))return 4;
  }
 }
}
