function spark(cv,curve,positive,h){const c=cv.getContext('2d'),w=cv.width=cv.offsetWidth*2;
 cv.style.height=h+'px';cv.height=h*2;if(!curve.length)return;
 const ys=curve.map(p=>p.equity),mn=Math.min(...ys,1000),mx=Math.max(...ys,1000);
 const col=positive?'#8cb31d':'#e05d4f',H=cv.height;
 const Y=v=>H-8-(v-mn)/(mx-mn||1)*(H-16),X=i=>i/(curve.length-1)*w;
 c.strokeStyle='rgba(156,156,158,.55)';c.lineWidth=1.4;c.setLineDash([6,6]);
 c.beginPath();c.moveTo(0,Y(1000));c.lineTo(w,Y(1000));c.stroke();c.setLineDash([]);
 c.beginPath();curve.forEach((p,i)=>i?c.lineTo(X(i),Y(p.equity)):c.moveTo(X(i),Y(p.equity)));
 c.strokeStyle=col;c.lineWidth=3.2;c.stroke();
 }
function lineChart(cv,series,log,h){const c=cv.getContext('2d'),w=cv.width=cv.offsetWidth*2;
 cv.style.height=h+'px';cv.height=h*2;const H=cv.height,L=112,R=w-16,T=16,B=H-44;
 const all=series.flatMap(s=>s.curve.map(p=>p.equity));
 let mn=log?200:Math.min(...all),mx=log?5000:Math.max(...all);
 if(!log){const pad=Math.max((mx-mn)*.08,15);mn-=pad;mx+=pad;}
 const tr=v=>log?Math.log10(Math.max(v,1)):v;
 const Y=v=>T+(tr(mx)-tr(v))/(tr(mx)-tr(mn)||1)*(B-T);
 c.font='22px ui-monospace,monospace';
 for(let i=0;i<=4;i++){const v=log?Math.pow(10,tr(mn)+(tr(mx)-tr(mn))*i/4):mn+(mx-mn)*i/4,y=Y(v);
  c.strokeStyle='#232a20';c.lineWidth=1;c.setLineDash([6,6]);
  c.beginPath();c.moveTo(L,y);c.lineTo(R,y);c.stroke();c.setLineDash([]);
  c.fillStyle='#9a968c';c.textAlign='right';
  c.fillText(log?(v>=1000?'$'+(v/1000).toFixed(v>=10000?0:1)+'k':'$'+Math.round(v)):pct((v/1000-1)*100,(mx-mn)<60?1:0),L-10,y+7);}
 const base=log?1000:1000;c.strokeStyle='rgba(156,156,158,.6)';c.setLineDash([8,8]);
 c.beginPath();c.moveTo(L,Y(base));c.lineTo(R,Y(base));c.stroke();c.setLineDash([]);
 const dates=series[0].curve.map(p=>p.date);
 c.fillStyle='#9a968c';c.textAlign='left';
 let lastYear='',lastX=-999;
 dates.forEach((d,i)=>{const y=d.slice(0,4),x=L+i/(dates.length-1)*(R-L);
  if(y!==lastYear&&x-lastX>90){lastYear=y;lastX=x;c.fillText(y,x,H-10);}});
 series.forEach(s=>{c.strokeStyle=s.color;c.lineWidth=(s.width||1.8)*2;
  if(s.dash)c.setLineDash([10,8]);c.beginPath();
  s.curve.forEach((p,i)=>{const x=L+i/(s.curve.length-1)*(R-L);i?c.lineTo(x,Y(p.equity)):c.moveTo(x,Y(p.equity))});
  c.stroke();c.setLineDash([]);});}
