"""Build a temporary browser test using the unmodified, offline page script."""
from pathlib import Path
import sys

CHECK = """
let n=0;
for(const scope of ['seen','unseen'])for(const unit of ['rep','item','cell'])
for(const filter of ['all','joint','loss','extra','back'])for(const order of ['id','cost','success']){
 if(unit!=='rep'&&filter==='back')continue;
 for(const [id,key] of Object.entries({scope,unit,filter,order}))el(id).value=key;
 el('order').dispatchEvent(new Event('change'));
 const list=data[scope][unit];
 const expected=list.filter(([name,tag,c,s])=>filter==='all'||
   (filter==='back'&&tag==='回退')||(filter==='joint'&&s>=0&&c<0)||
   (filter==='loss'&&s<0)||(filter==='extra'&&s>=0&&c>=0&&tag!=='回退'));
 const rows=[...el('rows').rows].filter(r=>r.cells.length===5);
 if(list.length!==({item:20,cell:scope==='seen'?120:80,rep:64})[unit]||
    rows.length!==expected.length||/NaN|Infinity|undefined/.test(document.body.innerText))
    throw Error('table');
 if(order!=='id')expected.sort((a,b)=>order==='cost'?a[2]-b[2]:a[3]-b[3]);
 for(let k=0;k<expected.length;k++){
   const cells=rows[k].cells, x=expected[k];
   if(cells[0].textContent!==x[0]||cells[1].textContent!==x[1]||
      Math.abs(parseFloat(cells[2].textContent)-x[2])>.000051||
      Math.abs(parseFloat(cells[3].textContent)-x[3])>.000051)throw Error('order or value');
 }
 n++;
}
document.body.textContent='PASS '+n+' browser combinations';
"""
if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    html = source.read_text(encoding="utf8")
    with output.open("x", encoding="utf8") as f:
        f.write(html.replace("</script>", CHECK+"</script>"))
