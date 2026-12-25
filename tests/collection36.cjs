// node tests/collection36.cjs path/to/SkinLab_3_6.html
const fs=require('node:fs'), assert=require('node:assert/strict'), vm=require('node:vm')
const html=fs.readFileSync(process.argv[2],'utf8')
const code=html.split('<script>')[1].split('</script>')[0]
class Node {
 children=[]
 setAttribute(k,v){this[k]=v}
 append(...v){this.children.push(...v)}
 replaceChildren(){this.children=[]}
 click(){this.onclick()}
}
const dom=Object.fromEntries(Array.from(html.split('<script>')[0].matchAll(/ id="(\w+)"/g), m=>[m[1],new Node()]))
const document={createElement:()=>new Node(),getElementById:k=>dom[k]}
vm.runInNewContext(code+`
for(const id of ['anime','reference','confirmed']){
 $(id).click()
 assert.equal(group,id)
 assert.equal($('z').href.split(',')[1],groups[id].zip)
 for(const direction of ['back','front','face']){
  $(direction).click()
  assert.equal($('gallery').children.length,6)
  assert.equal($(direction)['aria-pressed'],'true')
  for(const [i,node] of $('gallery').children.entries()){
   const item=groups[id].items[i]
   const row=node.children[1].children
   assert.equal(row.length,(direction!=='face'&&id==='anime')?3:2)
   for(const [idx,k] of [[-1,'after'],[-2,'before']]){
    assert.equal(row.at(idx).children[0].children[0].src.split(',')[1],item[k][direction==='back'?'back':'front'])
   }
   assert.equal(node.children.at(-1).children.at(-1).href.split(',')[1],item.png)
  }
 }
}
console.log('PASS 3 groups, 3 views, 18 downloads and 3 ZIP links')
`,{document,assert,console})
