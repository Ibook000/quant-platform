let paperId=null;
function paperList(){const out=[{id:D.paper_strategy_id,p:D.paper}];
 Object.entries(D.papers||{}).forEach(([id,p])=>{if(id!==D.paper_strategy_id)out.push({id,p})});return out}
function viewPaper(){const list=paperList();
 if(!paperId||!list.find(x=>x.id===paperId))paperId=list[0].id;
 const p=list.find(x=>x.id===paperId).p,h=p.history;
 const strat=D.strategies.find(s=>s.id===paperId)||{};const topk=strat.topk||4;
 const eqs=h.map(x=>x.equity);let peak=-1e18,maxdd=0;
 eqs.forEach(v=>{peak=Math.max(peak,v);maxdd=Math.min(maxdd,(v/peak-1)*100)});
 const pnls=h.map(x=>x.pnl_pct),best=Math.max(...pnls),worst=Math.min(...pnls);
 const days=Math.max(1,Math.round((new Date(p.last_decision)-new Date(p.start_date))/864e5)+1);
 const longs=p.positions.filter(x=>x.side==='long'),shorts=p.positions.filter(x=>x.side==='short');
 const group=(title,list,color)=>list.length?`<div class="panel">
  <div class="gtitle" style="color:${color}">${title}</div>
  ${list.map(x=>{const mx=Math.max(...list.map(y=>Math.abs(y.weight_pct)));
   return `<div class="posrow"><div class="top"><span class="coin mono">${x.coin}</span>
   <span class="mid mono">仓位 ${Math.abs(x.weight_pct).toFixed(1)}% · 分数 ${x.score.toFixed(3)} · ${price(x.price)}</span>
   <span class="mono ${cls(x.amount)}" style="font-weight:600">${money(Math.abs(x.amount))}</span></div>
   <div class="bar"><i style="width:${Math.abs(x.weight_pct)/mx*100}%;background:${color}"></i></div></div>`}).join('')}</div>`:'';
 const maxScore=Math.max(...p.ranking.map(x=>Math.abs(x.score)),.001);
 const stat=(l,v,hint,c='')=>`<div class="card"><div class="l">${l}</div>
  <div class="v mono ${c}">${v}</div>${hint?`<div class="h">${hint}</div>`:''}</div>`;
 return `<section>
 <div class="utabs" style="margin:0 0 18px">${list.map(x=>{const s=D.strategies.find(y=>y.id===x.id);
  return `<button class="${x.id===paperId?'on':''}" onclick="paperId='${x.id}';render()">${s?s.name:x.id} · ${money(x.p.equity)}</button>`}).join('')}</div>
 <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start">
 <div><p class="sub" style="margin:0">模拟盘总资产 · 本金 $1,000.00（假钱，不下真单）</p>
 <div class="big mono">${money(p.equity)}</div>
 <div class="mono ${cls(p.total_return_pct)}" style="margin-top:8px;font-size:18px;font-weight:600">${pct(p.total_return_pct)} · ${money(p.equity-p.start_equity)}</div></div>
 <button class="updbtn" onclick="loadData()">↻ 更新</button></div>
 <p class="dim" style="margin-top:8px;font-size:12px">${p.start_date} 开始 · 最近一次调仓 ${p.last_decision} · 数据更新于 ${p.updated_at}（每天早上自动更新）</p>
 <div class="panel" style="padding:12px"><h2 style="font-size:14px;font-weight:500;color:var(--dim);padding:0 4px">钱的变化（净值曲线）</h2>
 <canvas id="paperchart" style="margin-top:8px"></canvas>
 ${h.length<=1?`<p class="dim" style="font-size:12px;margin:8px 4px 0">刚开仓第一天，还没有盈亏记录；明天早上更新后这里会出现第一天的涨跌。</p>`:''}</div>
 <div class="cards">
 ${stat('已运行',days+' 天')}
 ${stat('最惨回撤',h.length>1?maxdd.toFixed(2)+'%':'—','从最高点最多跌了多少')}
 ${stat('最好的一天',pct(best),'',cls(best))}
 ${stat('最差的一天',pct(worst),'',cls(worst))}
 ${stat('做多总仓位',(p.long_gross*100).toFixed(1)+'%','买入那一边的总金额占比','pos')}
 ${stat('做空总仓位',(p.short_gross*100).toFixed(1)+'%','卖空那一边的总金额占比','neg')}
 ${stat('总仓位',Math.round((p.long_gross+p.short_gross)*100)+'%','不加杠杆，约等于本金')}
 ${stat('净仓位',((p.long_gross-p.short_gross)*100>=0?'+':'')+((p.long_gross-p.short_gross)*100).toFixed(1)+'%','多空相抵后偏向哪边')}
 </div>
 <h2 style="margin-top:24px">现在持有啥</h2>
 <p class="sub">买入（做多）排名最前的 ${topk} 个，卖空（做空）排名最后的 ${topk} 个。做空就是赌它跌，跌了赚钱、涨了亏钱。</p>
 ${group('做多（买入）',longs,'var(--long)')}${group('做空（卖空）',shorts,'var(--short)')}
 <h2 style="margin-top:24px">${p.coins.length} 个币今日排名</h2>
 <p class="sub">每天按策略规则给每个币排名：越靠前越强。前 ${topk} 名买入，后 ${topk} 名做空，中间的不碰。</p>
 <div class="panel">${p.ranking.map((x,i)=>{const act=i<topk?['买入','pos']:i>=p.ranking.length-topk?['做空','neg']:['不碰','dim'];
  return `<div class="rankrow" style="background:${i<topk?'rgba(140,179,29,.12)':i>=p.ranking.length-topk?'#33211e':'transparent'}">
  <span class="no mono">${i+1}</span><span class="coin mono">${x.coin}</span>
  <div class="scorebar"><i style="background:${x.score>=0?'var(--long)':'var(--short)'};${x.score>=0?'left:50%':'right:50%'};width:${Math.abs(x.score)/maxScore*50}%"></i></div>
  <span class="mono ${cls(x.score)}" style="width:64px;text-align:right;font-size:14px">${x.score.toFixed(3)}</span>
  <span class="mono dim price" style="width:80px;text-align:right;font-size:12px">${price(x.price)}</span>
  <span class="${act[1]}" style="width:40px;text-align:right;font-size:12px;font-weight:500">${act[0]}</span></div>`}).join('')}</div>
 <h2 style="margin-top:24px">调仓记录</h2>
 <p class="sub">每天调仓一次，还在名单里的币继续拿着，跌出名单才换。</p>
 <div class="panel">${p.trades.length?[...p.trades].reverse().slice(0,30).map(t=>
  `<div class="traderow"><span class="mono dim" style="font-size:12px">${t.date.slice(5)}</span>
  <span class="mono" style="width:56px;font-weight:600">${t.coin}</span>
  <span class="mono dim" style="flex:1">${t.from_pct.toFixed(1)}% → ${t.to_pct.toFixed(1)}%</span>
  <span class="mono ${t.amount>0?'pos':'neg'}">${t.amount>0?'买':'卖'} ${money(Math.abs(t.amount))}</span></div>`).join('')
  :`<p class="dim" style="padding:12px;font-size:14px;margin:0">还没有调仓记录。</p>`}</div>
 <div class="panel" style="padding:16px;margin-top:24px"><h2>这个策略是怎么玩的</h2>
 <p class="dim" style="margin-top:8px;font-size:14px;line-height:24px">${strat.desc||''}</p>
 <p class="dim" style="margin-top:8px;font-size:14px;line-height:24px">假钱模拟盘，本金 $1,000，不下真单。手续费按 0.03% 扣，资金费率照付照收。${strat.caveat||''}</p></div>
 </section>`}
