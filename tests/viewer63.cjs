const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const root=process.argv[2];
const html=fs.readFileSync(path.join(root,"viewer.html"),"utf8");
const scripts=[...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,2);
const data=JSON.parse(scripts[0][1]);
const nodes={};
for(const key of ["changes","group","data","views","strip","compare","note","bundle","zoom"]){
  const classes = new Set;
  nodes[key]={value:"D",style:{setProperty(){}},classList:{
    toggle(k,force){if(force ?? !classes.has(k))classes.add(k);else classes.delete(k);return classes.has(k)},
    has(k){return classes.has(k)}
  },setAttribute(k,v){this[k]=v},querySelector:()=>({focus(){}})};
}
nodes.data.textContent=scripts[0][1];
const document={getElementById:k=>nodes[k]};
vm.runInNewContext(scripts[1][1], {document});
for(const [group,n] of Object.entries({D:4,E:4,B:4,S:6})){
 assert.equal(data[group].length,n);
 nodes.group.onchange({target:{value:group}});
 assert(fs.existsSync(path.join(root,nodes.bundle.href)));
 for(const row of data[group]){
   assert(nodes.note.textContent.startsWith(row.id));
   assert(nodes.note.textContent.includes(row.context))
   if(group==="D"||group==="E") assert(row.context.includes("표"))
   if(group==="E") assert(row.context.includes("별도 검증"))
   for(const v of row.versions.slice(1)){
     const count=Object.values(v.delta).reduce((a,b)=>a+b,0)
     assert.equal(v.status,count?count+"픽셀 변경":"직전과 동일")
     for(const [site,n] of Object.entries(v.delta)){
       assert(nodes.changes.innerHTML.includes(site+' <strong>'+n+'</strong>'))
     }
   }
   assert.equal(row.versions.length,group==="E"?2:3);
   for (let i=0;i<5;++i){
     nodes.views.onclick({target:{closest:()=>({dataset:{id:i}})}});
     assert.equal(nodes.compare.classList.has("uv"),i===4);
     for(const v of row.versions){
       assert(nodes.compare.innerHTML.includes(v.images[i]));
       assert(nodes.compare.innerHTML.includes('href="'+v.images[4]+'"'));
       assert(nodes.compare.innerHTML.includes('download="'+row.id+'-'+v.name+'.png"'));
       const image=Buffer.from(v.images[i].split(",")[1],"base64");
       assert.equal(image.readUInt32BE(16),i===4?64:360);
       assert.equal(image.readUInt32BE(20),i===4?64:480);
     }
   }
   document.onkeydown({key:"ArrowRight",target:{},preventDefault(){}});
 }
 assert(nodes.note.textContent.startsWith(group+"001"));
}
nodes.zoom.onclick();
assert(nodes.compare.classList.has("zoom"));
console.log("Viewer verified 18 references, all five views, group switching, keyboard wrap and zoom.");
