// Offline gallery test. Run with node tests/collection40.cjs path/to/SkinLab_4_0.html
const fs = require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const [page, body] = fs.readFileSync(process.argv[2],"utf8").split("<script>");
const count=Number(process.argv[3] || 7);
const els={};
class Element {
  children=[]; dataset={}; textContent="";
  setAttribute(k,v){this[k]=v}
  append(...values){this.children.push(...values)}
  replaceChildren(...values){this.children=values}
  querySelectorAll(key){assert.equal(key,"button");return this.children}
  addEventListener(k,cb){this[k]=cb}
  getBoundingClientRect(){return {left:0,right:20}}
}
for(const m of page.matchAll(/\bid="([^"]+)"/g)) {
  els[m[1]]=new Element();els[m[1]].id=m[1];
}
for (const id of ["face","zoom"]) {
 const division=page.split('id="'+id+'"')[1].split("</div>")[0];
 for(const b of division.matchAll(/<button id="(\w+)">([^<]*)/g)){
   els[b[1]].textContent=b[2];els[id].append(els[b[1]])
 }
}
const document=Object.assign(new Element(),{getElementById:k=>els[k],createElement:()=>new Element()});
const script=body.split("</script>")[0];
vm.runInNewContext(script+String.raw`
assert.equal(items.length,count);
assert.equal($('list').children.length,count);
for(let n=0;n<items.length;n++){
  $('list').children[n].click();
  const c=items[n];
  assert.equal($("num").textContent,c.code);assert.equal($("name").textContent,c.name);
  assert.equal($("art").src,png(c.art));assert.equal($("features").children.length,3);
  for(const [id,k] of [["old","a"],["new","b"]]){
    assert.equal($(id+"P").href,png(c[k].png));
    const texture=Buffer.from(c[k].png,"base64");
    assert.equal(texture.readUInt32BE(16),64);assert.equal(texture.readUInt32BE(20),64)
  }
  for(let i=0;i<4;i++){
    $('face').children[i].click();
    assert.equal($("new").src,png(c.b.views[i]));assert.equal($("old").src,png(c.a.views[i]));
    for (const k of ["a","b"]) {
      const image=Buffer.from(c[k].views[i],"base64");
      assert.equal(image.readUInt32BE(16),360);assert.equal(image.readUInt32BE(20),480);
    }
    for(const z of ['full','head','upper','lower']){
       $(z).click();assert.equal($("cards").dataset.zoom,z)
    }
  }
}
$("next").click();assert.equal(index,0);$("prev").click();assert.equal(index,items.length-1);
document.keydown({key:'ArrowRight',preventDefault(){}});assert.equal(index,0);
`,{document,assert,Buffer,count},{displayErrors:false})
console.log(count+" cases, "+2*count+" texture links, "+8*count+" views, zoom, keyboard and wraparound passed")
