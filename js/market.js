const SORTS=[['total','回测收益'],['maxdd','最大回撤'],['sharpe','夏普'],['annual','年化收益']];
function sorted(){return [...D.strategies].sort((a,b)=>(b[sortKey]??-1e18)-(a[sortKey]??-1e18))}
function paperLine(){const p=D.paper;return `模拟盘 ${money(p.equity)}（${pct(p.total_return_pct)}）`}
let query='';
function viewMarket(){const p=D.paper;
 const list=sorted().filter(s=>s.name.includes(query));
 return `<section>
 <h1>策略广场</h1>
 <p class="sub">浏览公开的量化策略，点击查看详情。回测 2022–2026 · $1,000 起算，已扣手续费和资金费。</p>
 <div style="margin-top:24px;display:flex;gap:10px;flex-wrap:wrap;align-items:center">
  <div class="searchwrap"><span>⌕</span>
  <input class="search" aria-label="搜索策略" placeholder="搜索策略…" value="${query}" oninput="query=this.value;render();const i=document.querySelector('.search');i.focus();i.setSelectionRange(i.value.length,i.value.length)"></div>
  <div class="segment">${[['total','收益率'],['annual','年化'],['sharpe','夏普'],['maxdd','回撤']].map(([k,n])=>
   `<button class="${sortKey===k?'on':''}" onclick="sortKey='${k}';render()">${n}</button>`).join('')}</div>
 </div>
 <div class="tablewrap">
 <div class="mhead"><div>策略</div><div>走势</div><div>收益率</div><div>年化收益</div><div>夏普</div><div>最大回撤</div><div>更新时间</div><div>方向</div></div>
 ${list.map(s=>{const pp=(D.papers||{})[s.id]||(s.id===D.paper_strategy_id?p:null);const live=!!pp;
  return `<button class="mrow" onclick="openDetail('${s.id}')">
   <div style="min-width:0"><div class="mname">${s.name}</div>
   <div class="mauthor">作者 篠原 · ${s.universe}${live?` · <span class="${cls(pp.total_return_pct)}">模拟盘 ${money(pp.equity)}（${pct(pp.total_return_pct)}）</span>`:''}</div></div>
   <canvas id="sp-${s.id}"></canvas>
   <div class="mono ${cls(s.total)}" style="font-size:14px">${pct(s.total)}</div>
   <div class="mono ${cls(s.annual)} hide-m" style="font-size:14px">${pct(s.annual)}</div>
   <div class="mono hide-m" style="font-size:14px">${s.sharpe==null?'—':s.sharpe.toFixed(2)}</div>
   <div class="mono neg hide-m" style="font-size:14px">${s.maxdd==null?'—':Math.abs(s.maxdd).toFixed(2)+'%'}</div>
   <div class="mono dim hide-m" style="font-size:13px">${live?pp.updated_at:'2026-12-26 02:00'}</div>
   <div><span class="dirpill ${s.topk?'ls':'bt'}">${s.topk?'多空':'做多'}</span></div>
  </button>`}).join('')||'<p class="dim" style="padding:16px;font-size:14px;margin:0">没有匹配的策略。</p>'}
 </div>
 </section>`}
