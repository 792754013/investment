// One post-cost rebalance per timestamp. Closed markets lock quantity and capital.
#include <math.h>
void replay(int n,int k,double *p,double *w,double *rate,double *can,double *volume,double *states,double *details){
 for(int j=0;j<n;j++){
   double *old=states+j*(k+1), *next=old+k+1, *info=details+j*5;
   int b=j*k;
   double before=old[0], locked=0, target=0, fee=0, scale=1;
   for(int i=0;i<k;i++){
     double value=old[1+i]*p[b+i];
     before+=value;
     if(can[b+i]) target+=w[b+i];
     else locked+=value;
   }
   double after=before;
   for(int it=0;it<10;it++){
     scale=target>0?fmin(1.,fmax(0.,(after-locked)/(after*target))):1.;
     fee=0;
     for(int i=0;i<k;i++)if(can[b+i]) fee+=rate[j]*fabs(after*scale*w[b+i]-old[i+1]*p[b+i]);
     after=before-fee;
   }
   next[0]=old[0];info[0]=fee;info[4]=before;
   for(int i=0;i<k;i++){
      double price=p[b+i],val=old[i+1]*price;
      next[i+1]=old[i+1];
      if(can[b+i]){
        double d=after*scale*w[b+i]-val;
        next[i+1]=after*scale*w[b+i]/price;
        next[0]-=d+fabs(d)*rate[j];
        info[1]+=fabs(d);
        // Approximate quote participation at fixed seven CNY per USDT for diagnostic only.
        double ratio=fabs(d)/(7.*volume[b+i]);
        if(ratio>0.01) info[2]++;
        if(info[3]<ratio)info[3]=ratio;
      }
   }
 }
}
