// node tests/collection39.cjs path/to/SkinLab_3_9_Director.html
const fs=require('node:fs'), assert=require('node:assert/strict'), vm=require('node:vm');
const html=fs.readFileSync(process.argv[2], 'utf8');
const [page, script]=html.split('<script>');
const nodes={};
class Node {
  children=[];
  style={setProperty(k,v){this[k]=v}};
  set id(k){nodes[k]=this}
  setAttribute(k,v){this[k]=v}
  replaceChildren(...x){this.children=x}
  append(...x){this.children.push(...x)}
  click(){this.onclick()}
  scrollIntoView(){this.visible=true}
}
for(const m of page.matchAll(/ id="(\w+)"/g)){
  assert(!nodes[m[1]]);nodes[m[1]]=new Node();
}
const document={createElement:()=>new Node(),getElementById:id=>nodes[id]};
vm.runInNewContext(script.split('</script>')[0]+String.raw`
assert.equal(current.code,'X08');
assert.equal($('pilots').children.length,4);
assert.equal($('rows').children.length,11);
for(let j=0;j<4;j++){
  $('pilots').children[j].click();assert.equal(current.fix,true);
  assert.equal(right,'pilot');assert.equal(left,'new');
}
let count=0,agree=0;
for(let i=0;i<11;i++){
  $('rows').children[i].children[0].children[0].click();
  const c=current;
  assert.equal($('code').textContent,data.items[i].code);
  assert.equal($('art').src,png(c.art));assert.equal(right,c.pick);
  assert.equal($('row'+c.code).className,'active');
  assert.equal($('rd').href,png(c.variants[right].png));
  assert.ok(c.action && c.why);
  if(c.fidelity===c.best)agree++;
  const options=Object.keys(c.variants).filter(k=>k!==right);
  assert.equal($('variants').children.length,options.length);
  count++;
  for(let j=0;j<options.length;j++){
    $('variants').children[j].click();
    assert.equal(left,options[j]);assert.equal($('ld').href,png(c.variants[left].png));count++;
    for(const f of [1,0]){
      $('face').children[f].click();
      assert.equal($('li').src,png(data.renders[c.variants[left].id][f]));
      assert.equal($('ri').src,png(data.renders[c.variants[right].id][f]));
      for(const z of [1,0]){
        $('zoom').children[z].click();assert.equal($('cards').className,z?'cards zoom':'cards');
      }
    }
  }
}
assert.equal(agree,8);
assert.equal(count,32);
`,{document,assert},{displayErrors:false});
console.log('11 cases, 32 textures, 64 views, all comparison, zoom and download links verified');
