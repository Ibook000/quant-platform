let D=null,tab='market',detailId=null,sortKey='total',showAbout=false,logScale=false,hiddenSet=new Set();
const COLORS=['#8cb31d','#5b8fc9','#c47f17','#9b7ec9','#8a93a6','#3aa6a0','#e05d4f','#b8860b'];
const STATUS={paper_trading:'模拟盘运行中',backtest_only:'仅回测',benchmark:'对照基准',archived:'已淘汰·留作对比'};
const $=id=>document.getElementById(id);
const pct=(v,d=2)=>v==null?'—':(v>0?'+':'')+v.toFixed(d)+'%';
const cls=v=>v==null?'':(v>=0?'pos':'neg');
const money=v=>(v<0?'-$':'$')+Math.abs(v).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
function price(v){if(v>=100)return '$'+v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
 if(v>=1)return '$'+v.toFixed(3);if(v>=0.01)return '$'+v.toFixed(4);return '$'+v.toPrecision(4)}
function badge(s){return s.status_key==='paper_trading'
 ?`<span class="badge paper"><span class="dot"></span>模拟盘运行中</span>`
 :`<span class="badge">${STATUS[s.status_key]||s.status}</span>`}
