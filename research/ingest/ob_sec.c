// Bybit 订单簿 jsonl（stdin）→ 每秒一行 double（stdout）。用法：ob_sec TICK
// 每行是该秒结束时的状态：s, bid, ask, bq, aq, 双边 1/2.5/5/10bp 深度(USDT), 吃进 10万/50万 USDT 的双边均价偏离 bp, 秒内 ofi1, ofi5(USDT), 消息数, 秒内平均中价, 最小/最大中价
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define N 4000000
static double q[2][N]; static int lo[2]={N,N},hi[2]={0,0}; static double tick;
static int bb=0,ba=0;
static void setq(int sd,int i,double v){ if(i<=0||i>=N)return; q[sd][i]=v; if(i<lo[sd])lo[sd]=i; if(i>hi[sd])hi[sd]=i;
  if(sd==0){ if(v>0&&i>bb)bb=i; else if(v==0&&i==bb){while(bb>lo[0]&&q[0][bb]==0)bb--; if(q[0][bb]==0)bb=0;} }
  else { if(v>0&&(i<ba||ba==0))ba=i; else if(v==0&&i==ba){while(ba<hi[1]&&q[1][ba]==0)ba++; if(q[1][ba]==0)ba=0;} } }
static void clr(){for(int s=0;s<2;s++){ if(lo[s]<=hi[s])memset(q[s]+lo[s],0,(hi[s]-lo[s]+1)*sizeof(double)); lo[s]=N;hi[s]=0;} bb=ba=0;}
static double dep(int sd,double mid,double bp){double x=0; if(sd==0){int e=(int)(mid*(1-bp/1e4)/tick); if(e<lo[0])e=lo[0]; for(int i=bb;i>=e&&i>0;i--)x+=q[0][i]*i*tick;}
  else{int e=(int)(mid*(1+bp/1e4)/tick); if(e>hi[1])e=hi[1]; for(int i=ba;i<=e;i++)x+=q[1][i]*i*tick;} return x;}
static double imp(int sd,double mid,double want){double g=0,c=0; int i=sd?ba:bb; while(i>0&&i<N&&(sd?i<=hi[1]:i>=lo[0])&&g<want){double v=q[sd][i]*i*tick; if(v>0){ if(v>want-g)v=want-g; g+=v; c+=v*i*tick;} i+=sd?1:-1;} return g>=want?fabs(c/g/mid-1)*1e4:NAN;}
int main(int c,char**v){ tick=atof(v[1]); size_t cap=1<<22; char*ln=malloc(cap); long cur=-1; double o1=0,o5=0,n=0,sm=0,mn=1e18,mx=0; ssize_t L;
 #define EMIT if(cur>=0&&bb&&ba&&bb<ba){double b=bb*tick,a=ba*tick,m=(a+b)/2; double r[24]={cur,b,a,q[0][bb],q[1][ba],dep(0,m,1),dep(1,m,1),dep(0,m,2.5),dep(1,m,2.5),dep(0,m,5),dep(1,m,5),dep(0,m,10),dep(1,m,10),imp(0,m,1e5),imp(1,m,1e5),imp(0,m,5e5),imp(1,m,5e5),o1,o5,n,n?sm/n:m,n?mn:m,n?mx:m,0}; fwrite(r,8,23,stdout);} o1=o5=n=sm=0;mn=1e18;mx=0;
 while((L=getline(&ln,&cap,stdin))>0){ char*t=strstr(ln,"\"ts\":"); if(!t)continue; long ts=atol(t+5); long s=ts/1000; int snap=strstr(ln,"\"snapshot\"")!=NULL;
  if(s>cur){EMIT cur=s;}
  int pb=bb,pa=ba; double pbq=pb?q[0][pb]:0,paq=pa?q[1][pa]:0,m0=pb&&pa?(pb+pa)*tick/2:0; if(snap)clr();
  for(int sd=0;sd<2;sd++){ char*p=strstr(ln,sd?"\"a\":[":"\"b\":["); if(!p)continue; p+=5; while(*p=='['||*p==','){ if(*p==','){p++;continue;} p++; if(*p!='"')break; char*e; double px=strtod(p+1,&e); p=strchr(e,'"'); p=strchr(p+1,'"'); double z=strtod(p+1,&e); p=strchr(e,']')+1;
     int i=(int)llround(px/tick); if(i<=0||i>=N)continue; if(!snap&&m0>0&&fabs(px/m0-1)<5e-4) o5+=(sd?-1:1)*(z-q[sd][i])*px; setq(sd,i,z);} }
  if(bb&&ba&&bb<ba){ double m=(bb+ba)*tick/2; n++; sm+=m; if(m<mn)mn=m; if(m>mx)mx=m;
   if(!snap&&pb&&pa){ double e=0; if(bb>=pb)e+=q[0][bb]; if(bb<=pb)e-=pbq; if(ba<=pa)e-=q[1][ba]; if(ba>=pa)e+=paq; o1+=e*m; } }
 } EMIT return 0;}
