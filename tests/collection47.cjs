// Verify the static report and interactive filters without network requests.
const assert = require("node:assert/strict")
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm")
const read = name => fs.readFileSync(path.join(process.argv[2], name), "utf8")
const rows = JSON.parse(read("observations.json")), grades = JSON.parse(read("grades.json"))
const page = read("index.html")
assert(page.includes('href="six.html"'))
const six = read("six.html")
assert.equal((six.match(/<figure>/g)||[]).length,40)
assert.equal((six.match(/download="S00[1-6]\.png"/g)||[]).length,6)
assert(six.includes('href="Classic_6.zip"'))
assert.equal((six.match(/download="previous-S00[13]\.png"/g)||[]).length,2)
const cards = [...page.matchAll(/<article data-code="([^"]+)" data-rank="(\d+)" data-flags="([^"]*)" data-title="([^"]+)">([\s\S]*?)<\/article>/g)]
  .map(([, code,rank,flags,title,body]) => ({dataset:{code,rank,flags,title},body}))
assert.equal(cards.length,50)
for(const [i,c] of cards.entries()) {
  const r=rows[i]
  assert.equal(c.dataset.code,r.code)
  assert(c.body.includes("<th>4.6</th>"))
  assert(c.body.includes(r.page))
  assert.equal((c.body.match(/data:image\/webp;base64,/g)||[]).length, r.regional && r.regional.scores ? 7 : 1)
  assert(c.body.includes("data:image/webp;base64,"))
  for(const v of ["v44","v47"])if(r[v])for(const k of ["hair","top"])assert(c.body.includes(r[v][k]))
}
const els={rank:{value:"all"},filter:{value:"all"},query:{value:""},reset:{},count:{}}
for(const el of Object.values(els))el.addEventListener=(k,f)=>{el[k]=f}
const document={getElementById:k=>els[k],querySelectorAll:()=>cards}
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0],{document})
const count=()=>cards.filter(c=>!c.hidden).length
assert.equal(count(),50)
for(const i of [35,36,38,40,41,42,43,45,46,49]){
  els.rank.value=String(i);els.rank.input();assert.equal(count(),5)
}
els.reset.onclick()
const keys=["hair","top","glasses","short","skirt","tie"]
const checks={
  changed:(g,i)=>Object.keys(rows[i].changed||{}).length>0,
  gain:g=>keys.some(k=>g.v44[k]===false&&g.v47[k]===true),
  loss:g=>keys.some(k=>g.v44[k]===true&&g.v47[k]===false),
  error:g=>g.v47.all===false,skip:g=>g.v47.all==null,failed:(g,i)=>!!rows[i].error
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
