function viewCompare(){const years=[...new Set(D.strategies.flatMap(s=>Object.keys(s.yearly)))].sort();
 return `<section><h1>回测对比</h1>
 <p class="sub">${D.strategies.length} 个策略放一起比 · 2022–2026 · 都从 $1,000 起算，已扣手续费和资金费</p>
 <div class="charthead"><h2>$1,000 假装交易五年，钱变成多少</h2>
 <div class="seg"><button class="${logScale?'':'on'}" onclick="logScale=false;render()">线性</button>
 <button class="${logScale?'on':''}" onclick="logScale=true;render()">对数</button></div></div>
 <div class="legend">${D.strategies.map((s,i)=>`<button class="lpill ${hidden.has(s.id)?'off':''}"
  onclick="hidden.has('${s.id}')?hidden.delete('${s.id}'):hidden.add('${s.id}');render()">
  <span class="cdot" style="background:${COLORS[i%COLORS.length]}"></span>${s.name}</button>`).join('')}</div>
 <canvas id="big" style="margin-top:12px"></canvas>
 <h2 style="margin-top:28px">逐年收益</h2>
 <div class="heat"><div class="hgrid" style="grid-template-columns:2.2fr repeat(${years.length},1fr)">
 <div></div>${years.map(y=>`<div class="dim" style="font-size:12px">${y}</div>`).join('')}
 ${D.strategies.map((s,i)=>`<button class="hn" onclick="openDetail('${s.id}')">
  <span class="cdot" style="background:${COLORS[i%COLORS.length]}"></span>${s.name}</button>
  ${years.map(y=>{const v=s.yearly[y];return `<div class="hcell mono ${cls(v)}"
   style="background:${v==null?'transparent':`color-mix(in srgb,${v>=0?'#8cb31d':'#e05d4f'} ${Math.min(Math.abs(v)/60,1)*38}%,transparent)`}">${v==null?'—':(v>0?'+':'')+Math.round(v)+'%'}</div>`}).join('')}`).join('')}
 </div></div>
 </section>`}
