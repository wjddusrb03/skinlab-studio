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
assert(page.includes('href="Classic_8_combinations.zip"'))
const outfits=read("outfits.html")
assert(page.includes('href="outfits.html"'))
assert.equal((outfits.match(/<img class="v[0-3]"/g)||[]).length,32)
assert.equal((outfits.match(/download="[1-4]_(bow|tie)_(long|short)\.png"/g)||[]).length,8)
const directions = Array.from({length:4},()=>({setAttribute(k,v){this[k]=v}}))
const group={dataset:{}}
vm.runInNewContext(outfits.split("<script>")[1].split("</script>")[0],{document:{getElementById:()=>group,querySelectorAll:()=>directions}})
for(const [i,btn] of directions.entries()){
  btn.onclick()
  assert.equal(group.dataset.view,String(i))
  assert.deepEqual(directions.map(b=>b["aria-pressed"]),directions.map(b=>String(b===btn)))
}
const cards = [...page.matchAll(/<article data-code="([^"]+)" data-rank="(\d+)" data-flags="([^"]*)" data-title="([^"]+)">([\s\S]*?)<\/article>/g)]
  .map(([, code,rank,flags,title,body]) => ({dataset:{code,rank,flags,title},body}))
assert.equal(cards.length,50)
for(const [i,c] of cards.entries()) {
  const r=rows[i]
  assert.equal(c.dataset.code,r.code)
  assert(c.body.includes("<th>4.8</th>"))
  assert(c.body.includes(r.page))
  assert.equal((c.body.match(/data:image\/webp;base64,/g)||[]).length, r.regional && r.regional.scores ? 7 + Object.keys(r.lens?.scores || {}).length : 1 + Object.keys(r.lens?.scores || {}).length)
  assert(c.body.includes("data:image/webp;base64,"))
  for(const v of ["v47","v48"])if(r[v])for(const k of ["hair","top"])assert(c.body.includes(r[v][k]))
}
const els={rank:{value:"all"},filter:{value:"all"},query:{value:""},reset:{},count:{}}
for(const el of Object.values(els))el.addEventListener=(k,f)=>{el[k]=f}
const document={getElementById:k=>els[k],querySelectorAll:()=>cards}
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0],{document})
const count=()=>cards.filter(c=>!c.hidden).length
assert.equal(count(),50)
for(const i of [51,52,53,54,55,56,57,62,63,72]){
  els.rank.value=String(i);els.rank.input();assert.equal(count(),5)
}
els.reset.onclick()
const keys=["hair","top","glasses","short","skirt","tie"]
const checks={
  changed:(g,i)=>Object.keys(rows[i].changed||{}).length>0,
  gain:g=>keys.some(k=>g.v47[k]===false&&g.v48[k]===true),
  loss:g=>keys.some(k=>g.v47[k]===true&&g.v48[k]===false),
  error:g=>g.v48.all===false,skip:g=>g.v48.all==null,failed:(g,i)=>!!rows[i].error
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
console.log("50 sources, chips, all 10 ranks and 6 outcome filters verified")
