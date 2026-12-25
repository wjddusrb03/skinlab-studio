// node tests/collection38.cjs path/to/SkinLab_3_8.html
const fs=require("node:fs"),assert=require("node:assert/strict"),vm=require("node:vm");
const html=fs.readFileSync(process.argv[2],"utf8"),source=html.split("<script>")[1].split("</script>")[0];
class N{
  children=[];style={};textContent="";
  setAttribute(k,v){this[k]=v}
  replaceChildren(...c){this.children=c}
  append(...c){this.children.push(...c)}
  click(){if(!this.disabled && this.onclick)return this.onclick()}
  scrollIntoView(){this.visible=true}
  focus(){}select(){}
}
const nodes=Object.fromEntries(Array.from(html.split("<script>")[0].matchAll(/ id="(\w+)"/g),m=>[m[1],new N()]));
let latest,stored,copied;
const document={createElement:tag=>{let n=new N();if(tag==="a")latest=n;return n},getElementById:id=>nodes[id]};
const ctx={document,assert,Buffer,localStorage:{getItem:()=>stored,setItem:(k,v)=>{stored=v}},navigator:{clipboard:{writeText:t=>{copied=t}}}};
vm.runInNewContext(source+String.raw`
assert.equal(items.length,11);assert.equal(data.held.length,7);
assert.equal(items.reduce((n,c)=>n+c.ops.length,0),14);
assert.equal(Object.keys(data.renders).length,28);
for (const pair of Object.values(data.renders)){
 for(const encoded of pair)assert.equal(Buffer.from(encoded,"base64").subarray(1,4).toString(),"PNG");
}
assert.equal($("list").children.length,11);
assert.equal($("copy").disabled,true);
for(let i=0;i<items.length;i++){
 $("list").children[i].click();
 const c=items[i];
 assert.equal($("num").textContent,c.code);
 assert.equal($("oldP").href,png(c.variants.old.png));
 assert.equal($("newP").href,png(c.variants.new.png));
 assert.equal($("new").src,png(data.renders[c.variants.new.id][0]));
 $("face").children[1].click();assert.equal($("new").src,png(data.renders[c.variants.new.id][1]));
 $("face").children[0].click();
 for(let j=0;j<4;j++){$("zoom").children[j].click();assert.equal($("oldBox").className,$("newBox").className)}
 $("zoom").children[0].click();
 const size=modes(c).length;
 assert.equal($("variant").hidden,size===1);
 if(size>1){
  for(let j=0;j<size;j++){
   $("switch").children[j].click();
   const key=modes(c)[j],v=c.variants[key];
   assert.equal($("newP").href,png(v.png));assert.equal($("newP").download,c.code+"_"+key+"_classic.png");
   assert.equal($("new").src,png(data.renders[v.id][0]));
  }
 }
 assert.equal(done(c),false);
 $("finish").children[1].click();
 $("fidelity").children[size+2].click();assert(done(c));
 assert($("summary").value.includes(c.code+" "+c.name+"  기준 / 차이 없음"));
 $("clear").click();assert(!done(c));
 $("finish").children[2].click();
 $("fidelity").children[size+1].click();
 assert.equal(answers[c.code][0],modes(c)[0]);
 assert.equal(answers[c.code][1],"new");
 assert(done(c));
}
$("next").click();assert($("records").visible);
assert($("summary").value.includes("일부 보완 3"));assert($("summary").value.includes("전체 보완 11"));
$("copy").click();$("export").click();
`,ctx);
assert.equal(copied,nodes.summary.value);assert.equal(latest.download,"SkinLab_3_8_choices.txt");
assert(decodeURIComponent(latest.href).endsWith(copied));
vm.runInNewContext(source+';assert.equal(items.filter(done).length,11);',{...ctx});
vm.runInNewContext(source+';assert.equal(items.filter(done).length,0);$("finish").children[1].click();assert(!stored);',{...ctx,localStorage:null});
console.log("OK: 11 scenes, 28 renders/PNG pairings, voting, progress, save, copy and missing storage");
