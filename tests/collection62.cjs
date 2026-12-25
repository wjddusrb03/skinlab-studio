// Verify the static report and interactive filters without network requests.
const assert = require("node:assert/strict")
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm")
const read = name => fs.readFileSync(path.join(process.argv[2], name), "utf8")
const rows = JSON.parse(read("observations.json")), grades = JSON.parse(read("grades.json"))
const page = read("index.html")
assert(page.includes('href="six.html"'))
const six = read("six.html")
for (const [name,size,prefix] of [["pilot",Object.keys(JSON.parse(read("pilot_verdict.json")).notes).length,"[A-Z]"],["poses",4,"P"],["fabric",4,"F"],["overlap",4,"Q"],["motion",4,"R"],["wrists",4,"T"],["collars",4,"V"],["glasses",4,"W"],["pockets",4,"X"],["covered",4,"Y"],["length",4,"Z"],["cast",4,"A"],["controls",8,"[OJ]"],["cropped",8,"C"],["six",6,"S"],["previous",4,"N"],["originals",10,"S"]]){
 const gallery=read(name+".html")
 assert(page.includes('href="'+name+'.html"'))
 assert.equal((gallery.match(/<img class="v[0-3]"/g)||[]).length,8*size)
 assert.equal((gallery.match(new RegExp('download="'+prefix+'[0-9]{3}-(?:6[.]1|6[.]2|개발본)[.]png"','g'))||[]).length,2*size)
 assert.equal((gallery.match(/<img class="art"/g)||[]).length,size)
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
  assert(c.body.includes("<th>6.2</th>"))
  assert(c.body.includes(r.page))
  for(const v of ["5.0","6.2"]) assert(c.body.includes("<b>"+v+" 선택</b>"))
  assert.equal((c.body.match(/data:image\/webp;base64,/g)||[]).length, r.regional && r.regional.scores ? 7 + Object.keys(r.lens?.scores || {}).length + Object.keys(r.measured?.upper?.scores || {}).length + Object.keys(r.local52?.scores || {}).length + Object.keys(r.focus54?.scores || {}).length : 1)
  assert(c.body.includes("data:image/webp;base64,"))
  for(const v of ["v50","v62"])if(r[v])for(const k of ["hair","top"])assert(c.body.includes(r[v][k]))
}
const els={rank:{value:"all"},filter:{value:"all"},query:{value:""},reset:{},count:{}}
for(const el of Object.values(els))el.addEventListener=(k,f)=>{el[k]=f}
const document={getElementById:k=>els[k],querySelectorAll:()=>cards}
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0],{document})
const count=()=>cards.filter(c=>!c.hidden).length
assert.equal(count(),50)
for(const i of [8, 14, 15, 17, 22, 23, 36, 39, 44, 53]){
  els.rank.value=String(i);els.rank.input();assert.equal(count(),5)
}
els.reset.onclick()
const keys=["hair","top","glasses","short","skirt","tie"]
const checks={
 bow:(g,i)=>rows[i].bow_votes.filter(v=>v==="y").length>=2,
 lostbow:(g,i)=>rows[i].bow_votes.filter(v=>v==="y").length>=2&&!rows[i].bow,
 falsebow:(g,i)=>rows[i].bow_votes.filter(v=>v==="n").length>=2&&!!rows[i].bow,
  short:g=>g.reference.short===true,
  missed:g=>g.reference.short===true && g.v62.short===false,
  falsearm:g=>g.reference.short===false && g.v62.short===false,
  changed:(g,i)=>Object.keys(rows[i].changed||{}).length>0,
  gain:g=>keys.some(k=>g.v50[k]===false&&g.v62[k]===true),
  loss:g=>keys.some(k=>g.v50[k]===true&&g.v62[k]===false),
  error:g=>g.v62.all===false,skip:g=>g.v62.all==null,failed:(g,i)=>!!rows[i].error
}
for(const [idx,key] of ["compact","rolled","glove","bare"].entries()){
 const has=(i,yes)=>rows[i].accessory_votes.filter(v=>v[idx]===yes).length>=2
 const pred=i=>idx===0?rows[i].local62?.compact:rows[i].local62?.ends?.[key]
 checks[key]=(_,i)=>has(i,"y")
 checks["miss_"+key]=(_,i)=>has(i,"y")&&!pred(i)
 checks["fp_"+key]=(_,i)=>has(i,"n")&&!!pred(i)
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
console.log("50 sources, chips, all 10 ranks and 24 outcome filters verified")
