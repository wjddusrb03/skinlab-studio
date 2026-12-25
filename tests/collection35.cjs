// node tests/collection35.cjs path/to/SkinLab_3_5.html
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm')
const html=fs.readFileSync(process.argv[2],'utf8'), source=html.split('<script>')[1].split('</script>')[0]
class El{
 children=[]
 append(...x){this.children.push(...x)}
 replaceChildren(){this.children=[]}
 setAttribute(k,v){this[k]=v}
 click(){this.onclick()}
 getContext(){return {createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData:i=>{this.rgba=i.data}}}
}
const ids=Array.from(html.split('<script>')[0].matchAll(/ id="(\w+)"/g),v=>v[1])
const dom=Object.fromEntries(ids.map(id=>[id,new El()]))
const env={assert,atob,Buffer,document:{getElementById:id=>dom[id],createElement:()=>new El()},console}
vm.runInNewContext(source+String.raw`
const shots=()=>cards.map(c=>Buffer.from(c.canvas.rgba))
const initial=shots()
assert.equal(initial.length,6)
for(const image of initial)assert.ok(image.some(x=>x>0))
const check=(key,stage)=>{
 const set=groups[key]
 assert.equal($('gallery').children.length,6)
 for(const [i,node] of $('gallery').children.entries()){
  const link=node.children[0].children[1],item=set.items[i][stage]
  assert.equal(link.href.split(',')[1],item.png)
  assert.ok(link.href.startsWith("data:image/png;base64,iVBOR"))
  assert.ok(Buffer.from(cards[i].rgba).equals(Buffer.from(item.raw,'base64')))
 }
 if(stage==='skin'){
  assert.equal($('archive').hidden,false)
  assert.equal($('archive').href.split(',')[1],set.archive)
  assert.ok(set.archive.startsWith('UEs'))
 }
}
check('New','skin')
for(const key of ['front','back']){
 $(key).click()
 assert.ok(shots().every((v,i)=>!v.equals(initial[i])))
}
$('angle').click()
$('before').click()
assert.ok($('archive').hidden)
check('New','before')
assert.equal(shots().map((v,i)=>v.equals(initial[i])?0:i+1).filter(Boolean).join(),'1,3,4,5')
$('fixed').click()
assert.ok($('before').hidden)
check('Confirmed','skin')
assert.ok(shots().every((v,i)=>!v.equals(initial[i])))
$('new').click()
check('New','skin')
assert.ok(shots().every((v,i)=>v.equals(initial[i])))
console.log('PASS gallery, all 18 PNG links, batch ZIPs, 3D and toggles')
`,env)
