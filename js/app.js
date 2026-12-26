function render(){document.querySelectorAll('.tab').forEach(b=>b.classList.toggle('on',b.dataset.tab===tab));
 $('app').innerHTML=detailId?viewDetail():tab==='market'?viewMarket():tab==='compare'?viewCompare():viewPaper();
 requestAnimationFrame(()=>{
  if(detailId){const s=D.strategies.find(x=>x.id===detailId);
   const bench=D.strategies.find(x=>x.status_key==='benchmark');
   if(s){const pp=(D.papers||{})[s.id]||(s.id===D.paper_strategy_id?D.paper:null);
    if(pp&&detailTab==='paper'){const hist=pp.history.length>1?pp.history.map(x=>({date:x.date,equity:x.equity}))
      :[{date:pp.start_date,equity:1000},{date:pp.last_decision,equity:pp.equity}];
     const bd=D.btc_daily||[];const base=bd.find(x=>x.date>=pp.start_date);
     const benchCurve=base?bd.filter(x=>x.date>=pp.start_date&&x.date<=pp.last_decision)
       .map(x=>({date:x.date,equity:1000*x.price/base.price})):[];
     lineChart($('big'),[{curve:hist,color:'#8cb31d',width:2.2},
      ...(benchCurve.length?[{curve:benchCurve,color:'#8a93a6',width:1.5}]:[])],logScale,260);}
    else lineChart($('big'),[{curve:s.curve,color:s.total>=0?'#8cb31d':'#e05d4f',width:1.8},
     ...(bench&&bench.id!==s.id?[{curve:bench.curve,color:'#8a93a6',width:1.5}]:[])],logScale,260);}}
  else if(tab==='market'){sorted().forEach(s=>{const a=$('sp-'+s.id),b=$('spm-'+s.id);
   if(a&&a.offsetWidth)spark(a,s.curve,s.total>=0,26);
   if(b&&b.offsetWidth)spark(b,s.curve,s.total>=0,52);});}
  else if(tab==='compare'){lineChart($('big'),D.strategies.map((s,i)=>({curve:s.curve,
   color:COLORS[i%COLORS.length],width:s.id===D.paper_strategy_id?2.8:1.8,
   dash:s.status_key==='benchmark'})).filter((s,i)=>!hiddenSet.has(D.strategies[i].id)),logScale,288);}
  else if(tab==='paper'){const pp=(paperList().find(x=>x.id===paperId)||paperList()[0]).p;const h=pp.history;
   const curve=h.length>1?h.map(x=>({date:x.date,equity:x.equity}))
    :[{date:pp.start_date,equity:1000},{date:pp.last_decision,equity:pp.equity}];
   lineChart($('paperchart'),[{curve,color:'#8cb31d',width:2.5}],false,208);}
 });}
function go(t){if(t==='paper'&&detailId)paperId=detailId;tab=t;detailId=null;render();window.scrollTo(0,0)}
function openDetail(id){detailId=id;const pp=(D.papers||{})[id]||(id===D.paper_strategy_id?D.paper:null);detailTab=pp?'paper':'backtest';render();window.scrollTo(0,0)}
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>go(b.dataset.tab));
function loadData(){fetch('data.json?t='+Date.now()).then(r=>r.json()).then(d=>{D=d;render();})
 .catch(()=>{$('app').innerHTML='<section><p class="neg">策略数据加载失败，稍后再打开。</p></section>'});}
loadData();
