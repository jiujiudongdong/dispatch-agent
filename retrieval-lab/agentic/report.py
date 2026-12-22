import json
from corpus import ROOT

import sys

v2 = "--v2" in sys.argv
prefix = "v2-" if v2 else ""
data = {}
for split in ["dev", "final"]:
    stats = json.loads(
        (ROOT / f"{prefix}{split}-report.json").read_text(encoding="utf8")
    )
    rows = [
        json.loads(line)
        for line in (ROOT / f"{prefix}{split}-traces.jsonl")
        .read_text(encoding="utf8")
        .splitlines()
    ]
    if v2:
        old = json.loads((ROOT / f"{split}-report.json").read_text(encoding="utf8"))
        if old["dataset"] != stats["dataset"]:
            raise ValueError("Incompatible datasets")
        previous = {
            r["case_id"]: r
            for r in map(
                json.loads,
                (ROOT / f"{split}-traces.jsonl")
                .read_text(encoding="utf8")
                .splitlines(),
            )
        }
        if len(rows) != stats["overall"]["n"] or len(rows) != len(previous):
            raise ValueError("Incomplete evaluation")
        for row in rows:
            prior = previous[row["case_id"]]
            if prior["groups"] != row["groups"] or prior["question"] != row["question"]:
                raise ValueError("Case mismatch")
            row["old_codes"] = [h["code"] for h in prior["hits"]]
            row["delta"] = row.get("strict", {}).get("recall", 0) - prior.get(
                "strict", {}
            ).get("recall", 0)
        for key in [None, *stats["categories"]]:
            before = old["overall"] if key is None else old["categories"][key]
            current = stats["overall"] if key is None else stats["categories"][key]
            current["prior"] = before.get("strict")
            current["prior_ms"] = before["p95_ms"]
    data[split] = dict(stats=stats, rows=rows)
html = r"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>现场协作 · 智能检索验收</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f3f5f8;color:#17304a;font:15px/1.65 system-ui}header{background:#132d45;color:white;padding:22px 5%}main{margin:20px 5%}section,article{background:white;border:1px solid #dee5ec;border-radius:12px;padding:20px;margin-bottom:15px}input,button,select{font:inherit;border:1px solid #ccd7dc;border-radius:6px;padding:7px;margin:4px;max-width:100%}button{background:#087367;color:white;cursor:pointer}table{border-collapse:collapse;width:100%}td,th{text-align:left;border-bottom:1px solid #e4eaf0;padding:7px}h1,h2,h3{margin:3px 0}small{color:#586e86}pre{white-space:pre-wrap;overflow-wrap:anywhere}#cards{display:grid;grid-template-columns:minmax(280px,1fr) minmax(0,2fr);gap:16px}#list{max-height:760px;overflow:auto}#list button{text-align:left;display:block;background:white;color:#20405b;width:98%;border:0;border-bottom:1px solid #dde4ee}#list button:hover,#list button.on{background:#dbf1ef}summary{cursor:pointer;color:#087367}strong{color:#b04b20}
@media(max-width:800px){#cards{display:block}#list{max-height:240px}section{overflow:auto}td,th{font-size:12px}}
</style>
<header><h1>现场协作 · 智能检索验收</h1>20 卷合成资料　/　997 个段落　/　BGE + BM25 + 多语言 Cross-Encoder</header>
<main><section id="live" hidden><input style="width:70%" id="query" value="回放为什么没声音？另外，云视觉会上传整段录像吗？"><button id="run">实时检索</button><div id="result"></div></section>
<section><select id="split"><option value="final">最终留出集 · 50 题</option><option value="dev">开发集 · 150 题</option></select><select id="cat"><option>全部</option><option>场景问答</option><option>编号定位</option><option>跨文件</option><option>无依据</option></select>
<div id="metrics"></div><small>按每题前五条覆盖的必需来源比例计算召回率。完整率要求所有来源组均命中。MRR 只看首个命中。无依据题单独统计。耗时不含模型加载，补检节点含内部召回时间。</small></section>
<div id="cards"><section><input id="search" placeholder="题号、问题或案例编号"><select id="filter"><option>全部记录</option><option>未通过</option><option>补充检索</option><option>多问题</option><option>等效标注</option></select><div id="list"></div></section><article id="detail"></article></div></main>
<script>
const data=__DATA__, $=s=>document.getElementById(s), pct=x=>(100*x).toFixed(1)+"%";
const esc=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const failed=r=>r.groups.length?!r.usable.complete:r.status!=="insufficient";
function show(r){
 return '<h3>'+esc(r.question)+'</h3><b>'+(r.status==='sufficient'?'证据达到阈值':'证据不足 · 下列候选仅供排查')+' · '+r.elapsed_ms+' ms</b><p>拆问　'+r.parts.map(esc).join(' ／ ')+'</p>'+
 (r.groups?'<p>目标来源　'+r.groups.map(g=>g.join(' 或 ')).join(' ＋ ')+'</p>':'')+
 '<small>原问向量　'+r.baseline_codes.join(' · ')+'<br>拆问融合　'+r.fusion_codes.join(' · ')+'</small><h3>最终候选</h3>'+
 r.hits.map(h=>'<details><summary>'+esc(h.code)+'　'+esc(h.file)+' §'+h.block+'</summary>'+esc(h.text)+'</details>').join('')+
 '<h3>链路追踪</h3><small>'+r.trace_id+'</small>'+r.trace.map(e=>'<details><summary>'+e.node+'　'+e.ms+' ms　'+(e.first||e.status||e.top?.[0]?.code||'')+'</summary><pre>'+esc(JSON.stringify(e,null,2))+'</pre></details>').join('')
}
function refresh(){
 const d=data[$('split').value],cat=$('cat').value,s=cat==='全部'?d.stats.overall:d.stats.categories[cat];
 $('metrics').innerHTML='<p>可回答 '+s.positive+' 题，判为不足 '+s.abstained_positives+' 题　·　无依据识别 '+s.abstained_negatives+'/'+s.negative+'　·　补检 '+s.supplements+' 题　·　P95 '+s.p95_ms+' ms</p>'+
 (s.positive?'<table><tr><th>检索与计分方式</th><th>召回率@5</th><th>完整率@5</th><th>MRR@5</th></tr>'+Object.entries({baseline:'原问向量 · 严格',fusion:'拆问融合 · 严格',strict:'最终候选 · 严格',equivalent:'最终候选 · 等效',usable:'充分性过滤后 · 等效'}).map(([k,v])=>'<tr><td>'+v+'</td><td>'+pct(s[k].recall)+'</td><td>'+pct(s[k].complete)+'</td><td>'+s[k].mrr+'</td></tr>').join('')+'</table>':'');
 $('list').replaceChildren();$('detail').textContent="没有匹配记录";
 for(const r of d.rows){
  if(cat!=='全部'&&r.category!==cat)continue;
  if(![r.case_id,r.question,...r.groups.flat(),...r.hits.map(h=>h.code)].join(' ').toLowerCase().includes($('search').value.toLowerCase()))continue;
  if(![true,failed(r),r.trace.some(x=>x.node==='supplement'),r.parts.length>1,r.groups.some(g=>g.length>1)][$('filter').selectedIndex])continue;
  const b=document.createElement('button');b.textContent=(failed(r)?'△ ':'✓ ')+r.case_id+"　"+r.question;b.onclick=()=>{document.querySelector('#list .on')?.classList.remove('on');b.className='on';$('detail').innerHTML=show(r)};$('list').append(b)
 }
 $('list').firstChild?.click()
}
for(const k of ['split','cat','filter','search'])$(k).oninput=refresh;refresh();
if(location.protocol==='http:')$('live').hidden=false;
$('run').onclick=async()=>{$('run').disabled=true;$('result').textContent='检索中…';try{const r=await fetch('/retrieve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:$('query').value})});$('result').innerHTML=r.ok?show(await r.json()):'请输入 1 至 600 字的问题'}finally{$('run').disabled=false}};
</script></html>"""
if v2:
    html = (
        html.replace("智能检索验收", "二轮检索对照")
        .replace("最终留出集", "原留出集回归")
        .replace("按每题前五条", "原留出集已使用，本次为回归对照。按每题前五条")
        .replace("strict:'最终候选 · 严格'", "prior:'V1 · 严格',strict:'V2 · 严格'")
        .replace("·　P95 '+s.p95_ms", "·　P95 '+s.prior_ms+' → '+s.p95_ms")
        .replace(
            "<option>等效标注</option>",
            "<option>等效标注</option><option>严格召回提升</option><option>严格召回下降</option>",
        )
        .replace("g.length>1)]", "g.length>1),r.delta>0,r.delta<0]")
        .replace(
            "'<small>原问向量",
            """(r.old_codes?'<p>V1 候选　'+r.old_codes.join(' · ')+'</p>':'')+
        r.trace.filter(n=>n.node==='supplement').map(n=>'<p>二轮检索　'+esc(n.seed)+' → '+esc(n.query)+'　新增 '+n.added+' 段</p>').join('')+
        '<small>原问向量""",
        )
    )
(ROOT / ("二轮检索对照.html" if v2 else "检索验收.html")).write_text(
    html.replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    ),
    encoding="utf8",
)
