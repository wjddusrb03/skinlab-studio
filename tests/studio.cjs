// Node.js 20+. Pass an exported Skin Lab 3.6 gallery and, optionally, an output folder for QA.
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm'),path=require('node:path'),zlib=require('node:zlib')
const html=fs.readFileSync(process.argv[2],"utf8"),source=html.split('<script>')[1].split('</script>')[0]
const dir=process.argv[3],mem=new Map()
let blob,copy
class El{
 children=[];width=336;height=448;value=''
 append(...kids){this.children.push(...kids)}
 replaceChildren(...kids){this.children=kids}
 setAttribute(k,v){this[k]=v}
 click(){if(!this.disabled)return this.onclick?.()}
 getContext(){return {createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData:i=>{this.rgba=i.data}}}
}
const ids=Array.from(html.split('<script>')[0].matchAll(/ id="(\w+)"/g),v=>v[1])
assert.equal(new Set(ids).size,ids.length)
let nextFrame=null
const run=code=>{
 const dom=Object.fromEntries(ids.map(id=>[id,new El()]))
 const env={assert,atob,Blob,document:{getElementById:id=>dom[id],createElement:()=>new El()},
   requestAnimationFrame:fn=>{nextFrame=fn;return 1},flush:()=>nextFrame(),
   localStorage:{getItem:k=>mem.get(k),setItem:(k,v)=>mem.set(k,v)},
   navigator:{clipboard:{writeText:t=>{copy=t}}},
   URL:{createObjectURL:b=>{blob=b;return 'blob:'},revokeObjectURL(){}},setTimeout:f=>f(),
   qa:(name,pixels)=>{if(dir)fs.writeFileSync(path.join(dir,name+(name.startsWith('batch')?'.zip':'.png')),pixels)},
   checkPNG:(file,rgba)=>{
    const raw=zlib.inflateSync(file.slice(41,-16))
    for(let y=0;y<64;y++)assert.ok(raw.subarray(y*257+1,(y+1)*257).equals(Buffer.from(rgba.subarray(y*256,(y+1)*256))))
   },console}
 vm.runInNewContext(source+code,env)
}
run(`
flush()
if(cases.length>1){
 const old=JSON.stringify(state)
 $('overview').click()
 qa('batchBase',zipGroup(0))
 $('batch').click()
 assert.equal($('grid').children.length,7)
 assert.equal($('work').hidden,true)
 assert.equal(JSON.stringify(state),old)
 assert.equal($('grid').children[1].children.length,5)
 assert.ok($('grid').children[1].children[2].children[0].rgba.some(v=>v>0))
 if(cases[0].outfits.length){
  $('grid').children[1].children[3].click()
  assert.equal(row().pick[1],9);assert.equal(row().pick[0],baseline(cases[0])[0])
  assert.ok(row().pinned)
  qa('batchCoat',zipGroup(0))
  $('modes').children[1].click();assert.equal(sheetMode,'back')
  $('grid').children[1].children[2].click()
  $('grid').children[1].children[2].click()
  assert.equal(JSON.stringify(state),old)
 }
 $('modes').children[2].click()
 if(cases[0].faces.length){
  $('grid').children[1].children[3].click()
  assert.equal(row().pick[0],7);assert.ok(row().pinned)
  assert.ok(same(row().pick.slice(1),baseline(cases[0]).slice(1)))
  $('sheetCopy').click()
  qa('batchA',zipGroup(0))
  if(cases.length>6)qa('batchExtra',zipGroup(6))
  $('grid').children[1].children[4].click()
  assert.equal(row().pick[0],8);assert.ok(row().pinned)
  $('grid').children[1].children[2].click()
  $('grid').children[1].children[2].click()
  assert.equal(JSON.stringify(state),old)
 }
 $('modes').children[0].click()
 for(let i=1;i<=6;i++){
  const cells=$('grid').children[i].children
  for(let j=2;j<=4;j++){
   const panel=cells[j].children[0]
   if(panel)qa('panel'+i+'_'+j,png(panel.rgba,panel.width,panel.height))
  }
 }
 $('grid').children[2].children[0].click();flush()
 assert.equal(state.index,1);assert.equal($('work').hidden,false)
}
for(let i=0;i<cases.length;i++){
 select(i);flush()
 assert.ok($('right').rgba.some(v=>v!==0))
 const c=scene(),model=models[c.arm]
 assert.equal(model.faces.length,72)
 assert.equal(model.index.length,4096)
 for(let k=0;k<c.layers.length;k++)assert.ok(same(mix(c,full(k)),c.layers[k]))
 assert.ok(same(row().pick,baseline(c)))
 qa('baseline'+(i+1),png(mix(c,row().pick)))
 if(c.signature){
  assert.ok(presets().some(([name])=>name==='3.6 원화 보정'))
  change(full(12));flush()
  assert.ok(valid(state));assert.ok(same(mix(c,row().pick),c.signature))
  change(baseline(c));select(i);flush()
 }else assert.ok(!allowed(c,12,1))
 const count=c.layers.length,heads=[0,1,2,...c.portraits.map((_,k)=>4+k),...c.faces.map((_,k)=>7+k)],n=heads.length
 assert.equal(valid(state),true)
 assert.equal($('portrait').hidden,!c.portraits.length)
 assert.equal($('expressions').hidden,!c.faces.length)
 assert.equal($('garment').hidden,!c.outfits.length)
 if(c.outfits.length){
  for(const [j,id] of [[1,10],[2,11],[3,9]]){
   $('cloth').children[j].click();flush()
   assert.equal(zoom,3)
   assert.equal(row().pick[1],id);assert.ok(valid(state))
   assert.ok(same(mix(c,row().pick),c.outfits[id-9]))
   assert.ok(!same($('left').rgba,$('right').rgba))
   const wrong=JSON.parse(JSON.stringify(state))
   wrong.rows[i].pick[2]=id;assert.ok(!valid(wrong))
  }
  $('zoom').click();flush();assert.equal(zoom,0)
  change(full(0));$('cloth').children[2].click();flush()
  assert.ok(same(row().pick,[0,11,0,0]))
  change(baseline(c));select(i);flush()
 }
 if(c.faces.length){
  for(const k of [7,8]){
   $('faces').children[k-6].click();flush()
   assert.equal(row().pick[0],k)
   assert.equal(zoom,1);assert.ok(valid(state))
   assert.ok(!same($('left').rgba,$('right').rgba))
   assert.ok(same(mix(c,row().pick),c.faces[k-7]))
   assert.ok(!same(c.faces[k-7],mix(c,baseline(c))))
  }
  $('faces').children[0].click();flush()
  assert.ok(same(row().pick,baseline(c)))
  select(i);flush()
 }
 if(c.portraits.length){
  const saved=mix(c,baseline(c))
  for(const [ix,val] of [[3,4],[1,5],[2,6]]){
   $('heads').children[ix].click();flush()
   assert.equal(row().pick[0],val)
   assert.equal(zoom,1)
   assert.ok(valid(state))
   assert.equal($('left').hidden,false)
   assert.ok(!same($('left').rgba,$('right').rgba))
   const pic=mix(c,row().pick)
   assert.ok(same(pic,c.portraits[val-4]))
   for(let px=0;px<4096;px++)if(model.index[px])assert.ok(same(pic.subarray(4*px,4*px+4),saved.subarray(4*px,4*px+4)))
   if(i===0)qa('head'+val,png($('right').rgba,336,448))
  }
  change(full(0));$('heads').children[1].click();flush()
  assert.ok(same(row().pick,[5,0,0,0]))
  const bad=JSON.parse(JSON.stringify(state))
  bad.rows[i].pick[1]=4
  assert.ok(!valid(bad))
  change(baseline(c));select(i);flush()
 }
 const coats=[...c.layers.map((_,k)=>k),...c.outfits.map((_,k)=>k+9)],m=coats.length
 for(let v=0;v<3*n*m*count;v++){
  const option=[heads[v%n],coats[Math.floor(v/n)%m],Math.floor(v/(n*m))%count,Math.floor(v/(n*m*count))]
  const raw=mix(c,option)
  checkPNG(png(raw),raw)
 }
 for(let a=0;a<4;a++){
  $('views').children[a].click();flush()
  const bytes=$('right').rgba
  assert.ok(bytes.filter((v,j)=>j%4===3&&v>0).length>15000)
  if(i===3||cases.length===1)qa('angle'+a,png(bytes,336,448))
 }
 $('compare').value='0';$('compare').onchange();flush()
 assert.equal($('left').hidden,false)
 assert.ok(same($('left').rgba,$('right').rgba))
 $('zoom').click();flush()
 assert.equal(zoom,1)
 assert.ok($('right').rgba.some(v=>v!==0))
 $('zoom').click();flush();assert.equal(zoom,2)
 $('zoom').click();flush();assert.equal(zoom,0)
 if(c.layers.length===4){
  $('pair').click();flush()
  assert.ok(same(row().pick,toned(c)))
  assert.ok(same(mix(c,row().pick),c.layers[3]))
  assert.ok(!$('diff').disabled)
  $('diff').click();flush()
  assert.ok(highlighted)
  assert.ok(same(mix(c,row().pick),c.layers[3]))
  $('diff').click();flush()
  assert.ok(!highlighted)
 }
 for(const [label,v] of presets())change(v)
}
select(0)
change(full(2))
$('presets').children[presets().findIndex(([label])=>label==='맞춤 전체')].click()
assert.ok(same(row().pick,full(1)))
$('undo').click()
assert.ok(same(row().pick,full(2)))
$('parts').children[0].children[1].children[0].click()
assert.equal(row().pick[0],0)
$('pin').click();$('copy').click();$('export').click()
assert.ok(row().pinned)
assert.equal(valid({}),false)
console.log("PASS",cases.length,"models,",cases.reduce((t,c)=>t+3*(3+c.portraits.length+c.faces.length)*c.layers.length*(c.layers.length+c.outfits.length),0),"RGBA exports, views, zoom, compare and undo")
`)
run(`assert.ok(row().pinned);assert.equal(row().pick[0],0);change(full(1));assert.equal(row().pinned,false)`)
assert.ok(copy.includes("Skin Lab 3.6"))
assert.equal(blob.type,'image/png')
mem.set([...mem.keys()][0],'{bad')
run(`assert.ok(valid(state));assert.equal(row().pinned,false)`)
