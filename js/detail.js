let detailTab='backtest',posTab='positions';
function viewDetail(){const s=D.strategies.find(x=>x.id===detailId);const p=(D.papers||{})[detailId]||(detailId===D.paper_strategy_id?D.paper:null);
 if(!s)return `<section><p class="dim" style="text-align:center;padding:64px 0">这个策略找不到了。</p></section>`;
 const live=!!p;
 const years=Object.entries(s.yearly),maxY=Math.max(...years.map(([,v])=>Math.abs(v)),1);
 const showPaper=live&&detailTab==='paper';
 const ret=showPaper?p.total_return_pct:s.total;
 return `<section>
 <button class="back" onclick="detailId=null;render()">← 策略广场</button>
 <div class="dtitle"><h1>${s.name}</h1><span class="dim" style="font-size:13px">作者 篠原</span>${badge(s)}</div>
 <p class="desc" style="max-width:800px">${s.desc}</p>
 <div style="margin-top:18px;display:flex;gap:32px;font-size:14px">
  <span><span class="dim">标的&nbsp;&nbsp;</span>${s.universe}</span>
  <span><span class="dim">因子&nbsp;&nbsp;</span>${s.id.startsWith('supertrend')?'超级趋势强度排名':s.id==='btc_hold'?'买入持有':'监督学习相对强弱打分'}</span>
  ${s.horizon?`<span><span class="dim">持有&nbsp;&nbsp;</span>${s.horizon} 天 · 买前 ${s.topk} 名、空后 ${s.topk} 名</span>`:''}</div>
 <div class="utabs">
  ${live?`<button class="${detailTab==='paper'?'on':''}" onclick="detailTab='paper';render()">模拟盘</button>`:''}
  <button class="${detailTab==='backtest'||!live?'on':''}" onclick="detailTab='backtest';render()">回测</button></div>
 <div class="metrics4">
  <div><div class="l">收益率</div><div class="v mono ${cls(ret)}">${pct(ret)}</div></div>
  <div><div class="l">年化收益</div><div class="v mono ${cls(s.annual)}">${pct(s.annual)}</div></div>
  <div><div class="l">夏普</div><div class="v mono">${s.sharpe==null?'—':s.sharpe.toFixed(2)}</div></div>
  <div><div class="l">最大回撤</div><div class="v mono neg">${s.maxdd==null?'—':Math.abs(s.maxdd).toFixed(2)+'%'}</div></div></div>
 <div class="charthead"><h2 style="color:var(--text);font-size:15px">累计收益 <span class="dim">ⓘ</span></h2>
 <div style="display:flex;gap:16px;align-items:center;font-size:12.5px;color:var(--dim)">
  <span><span style="display:inline-block;width:18px;height:2px;background:var(--long);vertical-align:middle;margin-right:6px"></span>${showPaper?'模拟盘收益':'回测收益'}</span>
  <span><span style="display:inline-block;width:18px;height:2px;background:#8a93a6;vertical-align:middle;margin-right:6px"></span>基准收益（BTC）</span>
  <div class="seg"><button class="${logScale?'':'on'}" onclick="logScale=false;render()">线性</button>
  <button class="${logScale?'on':''}" onclick="logScale=true;render()">对数</button></div></div></div>
 <canvas id="big" style="margin-top:8px"></canvas>
 ${showPaper?`<div class="utabs">
  <button class="${posTab==='positions'?'on':''}" onclick="posTab='positions';render()">持仓</button>
  <button class="${posTab==='trades'?'on':''}" onclick="posTab='trades';render()">成交记录</button></div>
 <div class="tablewrap" style="margin-top:16px">
 ${posTab==='positions'
  ?`<table class="dtable"><tr><th>标的</th><th>方向</th><th>仓位</th><th>开仓均价</th><th>现价</th><th>浮动盈亏</th></tr>
    ${p.positions.map(x=>`<tr><td>${x.coin}</td>
     <td class="${x.side==='long'?'pos':'neg'}">${x.side==='long'?'做多':'做空'}</td>
     <td class="mono dim">${money(Math.abs(x.amount))}（${Math.abs(x.weight_pct).toFixed(1)}%）</td>
     <td class="mono">${price(x.entry_price??x.price)}</td>
     <td class="mono">${x.current_price==null?'—':price(x.current_price)}</td>
     <td class="mono ${cls(x.pnl_usd)}" style="font-weight:600">${x.pnl_usd==null?'—':money(x.pnl_usd)+'（'+pct(x.pnl_pct)+'）'}</td></tr>`).join('')}
    ${p.floating_pnl_usd==null?'':`<tr><td colspan="5" class="dim">浮动盈亏合计（自最近调仓价${p.price_updated_at?'，现价 '+p.price_updated_at:''}）</td>
     <td class="mono ${cls(p.floating_pnl_usd)}" style="font-weight:600">${money(p.floating_pnl_usd)}</td></tr>`}</table>`
  :`<table class="dtable"><tr><th>时间</th><th>标的</th><th>方向</th><th>仓位变化</th><th>状态</th></tr>
    ${[...p.trades].reverse().slice(0,30).map(t=>`<tr>
     <td class="mono dim" style="font-size:13px">${t.date}</td><td>${t.coin}</td>
     <td class="${t.amount>0?'pos':'neg'}">${t.amount>0?'买入':'卖出'}</td>
     <td class="mono dim">${t.from_pct.toFixed(1)}% → ${t.to_pct.toFixed(1)}%（${money(Math.abs(t.amount))}）</td>
     <td class="dim">已成交</td></tr>`).join('')}</table>`}
 </div>
 <button class="primary" onclick="go('paper')">查看完整模拟盘（排名 / 成交记录）→</button>`:''}
 ${showPaper?'':`<h2 style="margin-top:32px">逐年收益（回测）</h2>
 <div style="margin-top:12px">${years.map(([y,v])=>`<div class="ybar">
  <span class="yr mono">${y}</span><div class="track">
  <div class="fill" style="background:${v>=0?'var(--long)':'var(--short)'};${v>=0?'left:50%':'right:50%'};width:${Math.abs(v)/maxY*50}%"></div></div>
  <span class="val mono ${cls(v)}">${pct(v,1)}</span></div>`).join('')}</div>
 ${s.caveat?`<p class="warn">⚠ ${s.caveat}</p>`:''}`}
 </section>`}
