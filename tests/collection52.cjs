// Verify the static report and interactive filters without network requests.
const assert = require("node:assert/strict")
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm")
const read = name => fs.readFileSync(path.join(process.argv[2], name), "utf8")
const rows = JSON.parse(read("observations.json")), grades = JSON.parse(read("grades.json"))
const page = read("index.html")
assert(page.includes('href="six.html"'))
const six = read("six.html")
assert.equal((six.match(/<figure>/g)||[]).length,30)
assert.equal((six.match(/download="S00[1-6]\.png"/g)||[]).length,6)
assert(six.includes('href="Classic_6.zip"'))
assert(page.includes('href="Classic_8_partial.zip"'))
const outfits=read("cropped.html")
assert(page.includes('href="cropped.html"'))
assert.equal((outfits.match(/<img class="v[0-3]"/g)||[]).length,64)
assert.equal((outfits.match(/download="C0\d\d-(?:5\.0|5\.2)\.png"/g)||[]).length,16)
const cast=read("cast.html")
assert(page.includes('href="cast.html"'))
assert.equal((cast.match(/<img class="v[0-3]"/g)||[]).length,32)
assert.equal((cast.match(/download="O00[1-4]-(?:5\.0|5\.2)\.png"/g)||[]).length,8)
assert.equal((cast.match(/<img class="art"/g)||[]).length,4)
for (const gallery of [outfits,cast]){
const directions = Array.from({length:4},()=>({setAttribute(k,v){this[k]=v}}))
const group={dataset:{}}
vm.runInNewContext(gallery.split("<script>")[1].split("</script>")[0],{document:{getElementById:()=>group,querySelectorAll:()=>directions}})
for(const [i,btn] of directions.entries()){
  btn.onclick()
  assert.equal(group.dataset.view,String(i))
  assert.deepEqual(directions.map(b=>b["aria-pressed"]),directions.map(b=>String(b===btn)))
}
}
const cards = [...page.matchAll(/<article data-code="([^"]+)" data-rank="(\d+)" data-flags="([^"]*)" data-title="([^"]+)">([\s\S]*?)<\/article>/g)]
  .map(([, code,rank,flags,title,body]) => ({dataset:{code,rank,flags,title},body}))
assert.equal(cards.length,50)
for(const [i,c] of cards.entries()) {
  const r=rows[i]
  assert.equal(c.dataset.code,r.code)
  assert(c.body.includes("<th>5.2</th>"))
  assert(c.body.includes(r.page))
  for(const v of ["5.0","5.2"]) assert(c.body.includes("<b>"+v+" 선택</b>"))
  assert.equal((c.body.match(/data:image\/webp;base64,/g)||[]).length, r.regional && r.regional.scores ? 7 + Object.keys(r.lens?.scores || {}).length + Object.keys(r.measured?.upper?.scores || {}).length + Object.keys(r.local52?.scores || {}).length : 1)
  assert(c.body.includes("data:image/webp;base64,"))
  for(const v of ["v50","v52"])if(r[v])for(const k of ["hair","top"])assert(c.body.includes(r[v][k]))
}
const els={rank:{value:"all"},filter:{value:"all"},query:{value:""},reset:{},count:{}}
for(const el of Object.values(els))el.addEventListener=(k,f)=>{el[k]=f}
const document={getElementById:k=>els[k],querySelectorAll:()=>cards}
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0],{document})
const count=()=>cards.filter(c=>!c.hidden).length
assert.equal(count(),50)
for(const i of [12,20,21,22,23,30,32,36,43,65]){
  els.rank.value=String(i);els.rank.input();assert.equal(count(),5)
}
els.reset.onclick()
const keys=["hair","top","glasses","short","skirt","tie"]
const checks={
 bow:(g,i)=>rows[i].bow_votes.filter(v=>v==="y").length>=2,
 lostbow:(g,i)=>rows[i].bow_votes.filter(v=>v==="y").length>=2&&!rows[i].bow,
 falsebow:(g,i)=>rows[i].bow_votes.filter(v=>v==="n").length>=2&&!!rows[i].bow,
  short:g=>g.reference.short===true,
  missed:g=>g.reference.short===true && g.v52.short===false,
  falsearm:g=>g.reference.short===false && g.v52.short===false,
  changed:(g,i)=>Object.keys(rows[i].changed||{}).length>0,
  gain:g=>keys.some(k=>g.v50[k]===false&&g.v52[k]===true),
  loss:g=>keys.some(k=>g.v50[k]===true&&g.v52[k]===false),
  error:g=>g.v52.all===false,skip:g=>g.v52.all==null,failed:(g,i)=>!!rows[i].error
}
for(const [key,fn] of Object.entries(checks)){
  els.filter.value=key;els.filter.input()
  assert.equal(count(),grades.filter(fn).length)
}
els.reset.onclick();els.query.value=rows[0].name;els.query.input()
assert.equal(count(),1)
for (const r of rows) {
  els.query.value=r.code;els.query.input()
  assert.equal(count(),1)
  assert.equal(cards.find(c=>!c.hidden).dataset.code,r.code)
}
console.log("50 sources, chips, all 10 ranks and 12 outcome filters verified")
