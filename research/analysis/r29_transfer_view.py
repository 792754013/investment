"""Offline comparison of all primary and supplementary portfolios."""

import json

import numpy as np
import pandas as pd
from r25_prepare import OUT, ROOT


def render():
    r = pd.read_csv(OUT / "06-main.csv")
    nav = np.load(ROOT / "06-main.npz")["paths"]
    payload = []
    for row in r.itertuples():
        name = (
            row.assets.replace(" ", " + ")
            if row.label.startswith("G")
            else {
                "M4": "四币",
                "M6": "六币",
                "M10": "十币",
                "M14": "十四币",
                "Dyn": "动态十四币",
            }.get(row.label, row.label)
        )
        payload.append(
            [
                row.tag,
                row.label,
                name,
                row.mode,
                round(row.final),
                round(row.cagr * 100, 2),
                round(-row.dd * 100, 2),
                round(row.sharpe, 2),
                round(row.fees),
                row.cuts,
                np.round(nav[row.id, ::1] / 10000, 8).tolist(),
            ]
        )
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>换币后，20 万元变成多少？</title>
<style>
body{background:#f3f4ef;color:#152e38;font:15px system-ui;margin:0 auto;padding:4vw;max-width:1080px}h1{font-size:clamp(25px,4vw,38px);margin:8px 0}small,p{color:#51646a;line-height:1.7}small{letter-spacing:1px}section{background:white;padding:20px;border-radius:16px;margin:16px 0}select{font:inherit;color:inherit;padding:8px;border:1px solid #b2c6c2;border-radius:8px;background:white;margin:4px 8px 4px 0}table{font-variant-numeric:tabular-nums;border-collapse:collapse;width:100%;white-space:nowrap}td,th{padding:10px 9px;text-align:right;border-bottom:1px solid #e2e9e9}td:first-child,th:first-child{text-align:left}th{font-weight:500;color:#60747a;font-size:13px}tr.active,tbody tr:hover{background:#e2f3ed}button{cursor:pointer;background:none;border:none;font:inherit;color:#026455;padding:0}svg{display:block;width:100%;margin:12px 0}b{color:#067461}em{color:#a75d16;font-style:normal}#legend{font-size:16px;line-height:1.8}.scroll{overflow:auto}#read{font-variant-numeric:tabular-nums;font-size:14px}input{width:100%;accent-color:#087867}
</style>
<small>历史研究　/　2022.01 — 2026.04　/　现货</small><h1>换币后，20 万元变成多少？</h1>
<p>选择组合与规则，再点表内名称查看净值。橙线固定为 BTC + ETH 在同一规则下的表现。单币 50% 组另有一半现金。</p>
<select id="group" aria-label="组合"><option value="core">双币与多币 · 固定带宽</option><option value="scale">多币 · 比例带宽</option><option value="single">单币 · 50% 上限</option><option value="whole">单币 · 100% 上限</option></select>
<select id="mode" aria-label="规则"><option value="D">快速日线 + 系统新闻</option><option value="C">快速日线</option><option value="B">原日线</option><option value="H">持有（动态组按年更新）</option><option value="N2">快速日线 + 单币新闻</option><option value="N3">快速日线 + 两类新闻</option></select>
<section><div id="legend"></div><svg viewBox="0 0 880 264" aria-label="组合与基准的逐日资产曲线"></svg><input type="range" aria-label="查看日期" id="date" min="0" max="1581" value="1581"><div id="read"></div></section>
<section class="scroll"><strong>各年收益率　·　2026 年仅前四个月</strong><table id="annual"></table></section>
<section class="scroll"><table><thead><tr><th>标的</th><th>期末元</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>成本元</th><th>减仓次数¹</th></tr></thead><tbody></tbody></table></section>
<p>¹ 各币保护窗口开始时实际卖出的币次。最大回撤按小时估计，主表按固定费率。部分小币存在成交容量限制。净值单位为万元，时间为 UTC，末点为 4 月 30 日收盘。单币新闻来自人工整理的历史案例，未覆盖所有资产。23 项主要比较经校正均未通过，历史排名不能当成未来胜率。</p>
<script>
const data=DATASET,$=s=>document.querySelector(s),g=$('#group'),m=$('#mode'),d=$('#date');
let sel='G8',line,ref;
function read(){const i=Number(d.value);$('#read').textContent=new Date(Date.UTC(2022,0,1+i)).toISOString().slice(0,10)+'　'+line[2]+' '+line[10][i].toFixed(2)+' 万　基准 '+ref[10][i].toFixed(2)+' 万';$('#cursor').setAttribute('transform','translate('+(48+808*i/1581)+',0)')}
function render(){
 const rows=data.filter(r=>r[0]===g.value&&r[3]===m.value).sort((a,b)=>b[4]-a[4]);line=rows.find(r=>r[1]===sel)||rows[0];sel=line[1];ref=data.find(r=>r[1]==='G0'&&r[3]===m.value);
 $('.scroll:last-of-type tbody').innerHTML=rows.map(r=>'<tr class="'+(r===line?'active':'')+'"><td><button data-id="'+r[1]+'">'+r[2]+'</button></td>'+[r[4].toLocaleString(),r[5].toFixed(2)+'%',r[6].toFixed(2)+'%',r[7].toFixed(2),r[8].toLocaleString(),r[9]].map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
 $('#legend').innerHTML='<b>━ '+line[2]+'　'+(line[4]/10000).toFixed(2)+' 万</b>　　 <em>━ BTC + ETH　'+(ref[4]/10000).toFixed(2)+' 万</em>';
 const periods=[0,365,730,1096,1461,1581];
 const yearly=r=>'<tr><td>'+r[2]+'</td>'+periods.slice(1).map((j,i)=>'<td>'+((r[10][j]/r[10][periods[i]]-1)*100).toFixed(2)+'%</td>').join('')+'</tr>';
 $('#annual').innerHTML='<tr><th>标的</th><th>2022</th><th>2023</th><th>2024</th><th>2025</th><th>2026</th></tr>'+yearly(line)+yearly(ref);
 const max=10*Math.ceil(Math.max(...line[10],...ref[10])/10);
 const path=(r,col)=>'<polyline fill="none" stroke="'+col+'" stroke-width="1.8" points="'+r[10].map((v,i)=>(48+808*i/1581)+','+(236-214*v/max)).join(' ')+'"/>';
 let svg='';
 for(let i=0;i<=4;i++){let y=236-214*i/4;svg+='<path d="M48 '+y+'H856" stroke="#e5eaeb"/><text x="3" y="'+(y+4)+'" fill="#537079" font-size="13">'+(max*i/4)+'</text>'}
 for(let i=0;i<5;i++)svg+='<text x="'+(48+365.25*i*808/1581)+'" y="258" fill="#537079" font-size="13">'+(2022+i)+'</text>';
 $('svg').innerHTML=svg+path(ref,'#c98b45')+path(line,'#067461')+'<path id="cursor" d="M0 15V236" stroke="#43566a" stroke-dasharray="3 3"/>';read()}
g.onchange=m.onchange=render;d.oninput=read;$('.scroll:last-of-type tbody').onclick=e=>{if(e.target.dataset.id){sel=e.target.dataset.id;render()}};render()
</script></html>"""
    (OUT / "compare.html").write_text(
        html.replace(
            "DATASET", json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    render()
