// node tests/collection37.cjs path/to/SkinLab_3_7.html
const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const html=fs.readFileSync(process.argv[2],"utf8"),source=html.split("<script>")[1].split("</script>")[0];
class N{
  children=[];style={};textContent="";
  setAttribute(k,v){this[k]=v}
  replaceChildren(...c){this.children=c}
  append(...c){this.children.push(...c)}
  click(){if(!this.disabled)this.onclick()}
  scrollIntoView(){}
}
const nodes=Object.fromEntries(Array.from(html.split("<script>")[0].matchAll(/ id="(\w+)"/g),m=>[m[1],new N()]));
const document={createElement:()=>new N(),getElementById:id=>nodes[id]};
vm.runInNewContext(source+String.raw`
assert.equal(diff.length,8);assert.equal(items.length,18);assert.equal(Object.keys(db.renders).length,32);
for(const pair of Object.values(db.renders)){
  for(const encoded of pair)assert.equal(Buffer.from(encoded,"base64").subarray(1,4).toString(),"PNG");
}
assert.equal(by('picks').children.length,8);
for(let i=0;i<8;i++){
  by("picks").children[i].click();
  assert.equal(by("analysis").hidden,true);assert.equal(by("cards").children.length,3);
  assert.equal(by("cards").children[1].children[1].children[0].textContent,"후보 A");
  const d=current(), index=order[d.code].indexOf("new");
  by("finish").children[index+1].click();by("fit").children[3].click();
  assert.equal(votes[d.code][0].key,"new");assert.equal(votes[d.code][1].key,"same");
  by("reveal").click();assert.equal(by("analysis").hidden,false);
  assert.equal(by("cards").children.length,d.dev?3:4);
  assert.equal(by("fields").children.length,8);
  assert.equal(by("logs").children.length,3);
}
by("toResults").click();
assert.equal(by("status").textContent,"선택 완료 8 / 8");
assert.ok(by("text").value.includes("3.7 8표"));
assert.ok(by("text").value.includes("차이 없음 8표"));
by("fit").children[1].click();assert.ok(by("text").value.includes("결과 공개 후 선택"));
by("art").click();assert.equal(by("cards").children[0].children[0].children[0].textContent,"원화 숨김");
for(const [filter,total] of [["all",18],["dev",12],["old",6]]){
  by("filter").onchange({target:{value:filter}});
  assert.equal(rows().length,total);
  for(let i=0;i<total;i++){
    by("picks").children[i].click();assert.equal(by("panel").hidden,!changed(current()));
    for(const side of ["back","front","face"]){
      by(side).click();
      const key=order[current().code][0],id=current().versions[key].id;
      assert.equal(by("cards").children[1].children[0].children[0].src,"data:image/png;base64,"+db.renders[id][side==="back"?1:0]);
    }
  }
}
`,{document,assert,Buffer});
console.log("Verified 18 scenes, 8 blind comparisons, views, manual references, export text and vote state.");
