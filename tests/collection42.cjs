// Smoke-test the offline gallery and every download without a browser or network.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path')
const root=process.argv[2] || 'generated/SkinLab_4_2'
const page=fs.readFileSync(path.join(root,'index.html'),'utf8')
const read=p=>fs.readFileSync(path.join(root,p))
class Element {
  children=[]
  append(...values){this.children.push(...values)}
  replaceChildren(){this.children=[]}
  setAttribute(k,v){this[k]=v}
}
const els=Object.fromEntries([...page.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element]))
const document={getElementById:k=>els[k],createElement:()=>new Element,addEventListener(k,f){this[k]=f}}
els.dataset.textContent=page.split('type="application/json">')[1].split('</script>')[0]
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],{document})
const check=(url,p)=>assert(Buffer.from(url.split(',')[1],'base64').equals(read(p)),p)
assert.equal(els.six.children.length,6)
assert.equal(els.others.children.length,10)
assert.equal(els.angles.children.length,4)
check(els.all.src,'Six_Classic.png')
for(const [index,b] of [...els.six.children,...els.others.children].entries()){
  b.onclick()
  const id='S'+String(index+1).padStart(3,'0')
  assert.equal(els.save.download,id+'.png')
  check(els.save.href,'skins/'+id+'.png')
  check(els.design.href,'designs/'+id+'.json')
  for (const [i,angle] of ['front','left','back','right'].entries()){
    els.angles.children[i].onclick()
    assert.equal(els.stage.children.length,index<6?4:3)
    check(els.stage.children.at(-1).children[0].src,'views/'+id+'/'+angle+'.png')
    for (const figure of els.stage.children) assert(figure.children[0].src.startsWith('data:image/png;base64,'))
  }
  document.keydown({key:'ArrowRight'})
  check(els.stage.children.at(-1).children[0].src,'views/'+id+'/front.png')
}
console.log('16 PNGs, 16 designs, 64 Blender views, 6 manual comparisons and keyboard navigation OK')
