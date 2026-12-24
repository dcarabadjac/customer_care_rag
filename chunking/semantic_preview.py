"""Create an interactive, offline chart of sentence similarity and chunk boundaries."""
import argparse
import json
from pathlib import Path

from .semantic import DEFAULT_THRESHOLD, sentences, similarities, split_scored


def select_text(path, source, page, count):
    from pipeline import read_parsed_documents
    for document in read_parsed_documents(path):
        if source and source.casefold() not in document.source.casefold():
            continue
        for item in document.pages:
            p = item.page
            if page is not None and p.number != page:
                continue
            text = p.body_text or (p.text if not p.tables and not p.note_block else "")
            if len(sentences(text or "")) >= min(count, 8):
                return text, f"{document.source} · стр. {p.number}"
    raise ValueError("Подходящая страница не найдена.")


def render(items, scores, title, threshold, max_chars):
    data = json.dumps({"sentences": items, "scores": scores, "title": title,
                       "threshold": threshold, "maxChars": max_chars}, ensure_ascii=False).replace("<", "\\u003c")
    return """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Семантический чанкинг</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;color:#17243a;background:#f5f7fb}
h1{margin-bottom:6px} .card{background:white;border:1px solid #dce3ec;border-radius:14px;padding:20px;margin:16px 0}
small,.muted{color:#53647b} svg{width:100%;display:block} input{width:min(420px,65%);vertical-align:middle}
.chunk{border-left:4px solid #4263cc;padding:8px 16px;margin:14px 0;background:white;border-radius:6px}
.sentence{padding:7px;border-radius:5px}.sentence:target{background:#fff0c2}
.legend{display:flex;gap:18px;flex-wrap:wrap}.dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:5px}
</style>
<h1>Семантический чанкинг</h1><p id="title" class="muted"></p>
<div class="card"><label>Порог сходства <strong id="value"></strong> <input id="threshold" type="range" min="-1" max="1" step="0.01"></label>
<p class="muted">При сходстве ниже порога начинается новый чанк, если накоплено достаточно текста. Лимит размера также создаёт границу.</p>
<div class="legend"><span><i class="dot" style="background:#4263cc"></i>Сходство</span>
<span><i class="dot" style="background:#dc3545"></i>Семантическая граница</span>
<span><i class="dot" style="background:#d18419"></i>Лимит размера</span></div>
<svg id="chart" viewBox="0 0 1000 330" role="img" aria-label="Сходство соседних предложений"></svg>
<p id="summary"></p><small>Нажмите на точку графика, чтобы перейти к следующему предложению.</small></div>
<h2>Полученные чанки</h2><div id="chunks"></div>
<script type="application/json" id="data">""" + data + """</script>
<script>
const d=JSON.parse(document.getElementById('data').textContent);
const byId=id=>document.getElementById(id);
byId('title').textContent=d.title+' · максимум '+d.maxChars+' символов';
const slider=byId('threshold');slider.value=d.threshold;
const ns='http://www.w3.org/2000/svg';
function el(tag,attrs={},text){const n=document.createElementNS(ns,tag);
for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n;}
function draw(){
const threshold=Number(slider.value);byId('value').textContent=threshold.toFixed(2);
const boundaries=new Map();let size=0;
d.sentences.forEach((s,i)=>{
if(i && size){const reason=size+1+s.length>d.maxChars?'size':
(size>=Math.max(1,Math.floor(d.maxChars/4))&&d.scores[i-1]<threshold?'semantic':null);
if(reason){boundaries.set(i,reason);size=0;}}
size+=s.length+(size?1:0);
});
const svg=byId('chart');svg.replaceChildren();
const lo=Math.min(0.5,...d.scores,threshold), hi=1;
const x=i=>65+(i-1)*900/Math.max(1,d.scores.length-1);
const y=v=>275-(v-lo)*245/(hi-lo||1);
for(let j=0;j<=5;j++){const v=lo+(hi-lo)*j/5, yy=y(v);
svg.append(el('line',{x1:65,x2:965,y1:yy,y2:yy,stroke:'#e1e6ef'}));
svg.append(el('text',{x:55,y:yy+5,'text-anchor':'end',fill:'#53647b','font-size':13},v.toFixed(2)));}
svg.append(el('line',{x1:65,x2:965,y1:y(threshold),y2:y(threshold),stroke:'#8491a5','stroke-dasharray':'5 5'}));
for(const [i,reason] of boundaries){svg.append(el('line',{x1:x(i),x2:x(i),y1:20,y2:275,
stroke:reason==='semantic'?'#dc3545':'#d18419','stroke-width':2,'stroke-dasharray':'4 3'}));}
svg.append(el('polyline',{points:d.scores.map((s,j)=>x(j+1)+','+y(s)).join(' '),fill:'none',stroke:'#4263cc','stroke-width':2}));
d.scores.forEach((s,j)=>{const i=j+1;const dot=el('circle',{cx:x(i),cy:y(s),r:4.5,fill:boundaries.get(i)==='semantic'?'#dc3545':boundaries.has(i)?'#d18419':'#4263cc',tabindex:0});
dot.append(el('title',{},'Предложения '+i+'–'+(i+1)+' · '+s.toFixed(4)));
dot.addEventListener('click',()=>{location.hash='sentence-'+i});svg.append(dot);
if(d.scores.length<=35||i%5===0)svg.append(el('text',{x:x(i),y:295,'text-anchor':'middle',fill:'#53647b','font-size':11},i));});
svg.append(el('text',{x:515,y:322,'text-anchor':'middle',fill:'#53647b','font-size':13},'Пара соседних предложений'));
const root=byId('chunks');root.replaceChildren();let section=null,n=0;
d.sentences.forEach((s,i)=>{if(!section||boundaries.has(i)){section=document.createElement('div');section.className='chunk';root.append(section);
const h=document.createElement('strong');h.textContent='Чанк '+(++n)+(boundaries.has(i)?' · '+(boundaries.get(i)==='semantic'?'смена темы':'лимит размера')+' · '+d.scores[i-1].toFixed(3):'');section.append(h);}
const p=document.createElement('div');p.className='sentence';p.id='sentence-'+(i+1);p.textContent=(i+1)+'. '+s;section.append(p);});
byId('summary').textContent=d.sentences.length+' предложений · '+n+' чанков · '+boundaries.size+' границ';
}
slider.addEventListener('input',draw);draw();
</script></html>"""



def save_chart(path, items, scores, title, threshold, max_chars):
    """Save a static chart alongside the interactive preview."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1400, 600), "#f5f7fb")
    draw = ImageDraw.Draw(image)
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    def font(size):
        try:
            return ImageFont.truetype(font_path, size)
        except OSError:
            return ImageFont.load_default(size=size)
    small, regular, heading = font(18), font(22), font(32)
    draw.text((55, 25), "Semantic chunking · adjacent sentence similarity", fill="#17243a", font=heading)
    draw.text((55, 72), title[:110], fill="#53647b", font=small)
    left, right, top, bottom = 100, 1340, 135, 470
    low = min([threshold, *scores]) - 0.025
    high = min(1.0, max([threshold, *scores]) + 0.04)
    def x(i):
        return left + (i - 1) * (right - left) / max(1, len(scores) - 1)
    def y(v):
        return bottom - (v - low) * (bottom - top) / (high - low)
    for j in range(6):
        v = low + (high - low) * j / 5
        yy = y(v)
        draw.line((left, yy, right, yy), fill="#dce3ec", width=2)
        draw.text((25, yy - 10), f"{v:.2f}", fill="#53647b", font=small)
    _, boundaries = split_scored(items, scores, max_chars, threshold)
    colors = {"semantic": "#dc3545", "size": "#d18419"}
    for boundary in boundaries:
        xx = x(boundary["index"])
        draw.line((xx, top, xx, bottom), fill=colors[boundary["reason"]], width=3)
    yy = y(threshold)
    for xx in range(left, right, 14):
        draw.line((xx, yy, min(xx + 8, right), yy), fill="#8491a5", width=2)
    points = [(x(i), y(v)) for i, v in enumerate(scores, 1)]
    if len(points) > 1:
        draw.line(points, fill="#4263cc", width=4)
    for i, (xx, yy) in enumerate(points, 1):
        color = next((colors[b["reason"]] for b in boundaries if b["index"] == i), "#4263cc")
        draw.ellipse((xx-5, yy-5, xx+5, yy+5), fill=color)
        draw.text((xx-8, bottom+10), str(i), fill="#53647b", font=small)
    draw.text((55, 530), f"Blue: cosine similarity    Red: semantic boundary    Orange: size limit    Threshold: {threshold:.2f}",
              fill="#17243a", font=regular)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--input", type=Path, default=Path("parsed/documents.jsonl"))
    parser.add_argument("--source", help="Часть имени исходного документа")
    parser.add_argument("--page", type=int)
    parser.add_argument("--limit-sentences", type=int, default=25)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--output", type=Path, default=Path("parsed/semantic-preview.html"))
    parser.add_argument("--chart", type=Path, help="Дополнительно сохранить график в PNG")
    args = parser.parse_args()
    if args.max_chars < 1 or args.limit_sentences < 2 or not -1 <= args.threshold <= 1:
        parser.error("Проверьте max-chars, limit-sentences и threshold.")
    try:
        if args.text_file:
            text, title = args.text_file.read_text(), args.text_file.name
        else:
            text, title = select_text(args.input, args.source, args.page, args.limit_sentences)
        items = sentences(text, args.max_chars)[:args.limit_sentences]
        if len(items) < 2:
            parser.error("Нужно хотя бы два предложения.")
        scores = similarities(items)
        chunks, boundaries = split_scored(items, scores, args.max_chars, args.threshold)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render(items, scores, title, args.threshold, args.max_chars), encoding="utf-8")
        if args.chart:
            save_chart(args.chart, items, scores, title, args.threshold, args.max_chars)
        print(f"{args.output.resolve()} · {len(items)} предложений · {len(chunks)} чанков")
        print("Границы:", [(b["index"], round(b["similarity"], 3), b["reason"]) for b in boundaries])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
