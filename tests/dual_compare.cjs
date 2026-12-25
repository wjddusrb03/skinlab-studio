// Run with Node.js 20+ and the path to an exported review HTML file.
const fs=require('node:fs'),assert=require('node:assert/strict'),vm=require('node:vm')
class Element{
 constructor(tag){this.tag=tag}
 children=[]; style={setProperty(k,v){this[k]=v}}
 append(...nodes){this.children.push(...nodes)}
 replaceChildren(...nodes){this.children=nodes}
 setAttribute(k,v){this[k]=v}
 scrollIntoView(){} focus(){} select(){this.selected=true}
 click(){if(!this.disabled)return this.onclick?.()}
}
const elements={},storage=new Map()
const document={getElementById(id){return elements[id]??=new Element(id)},createElement(t){return new Element(t)}}
let saved,copied
const html=fs.readFileSync(process.argv[2],"utf8")
const script=html.split("<script>")[1].split("</script>")[0]
const env={document,assert,window:{scrollTo(){},confirm:()=>true},Blob,setTimeout:fn=>fn(),URL:{createObjectURL:b=>{saved=b;return "blob:"},revokeObjectURL(){}},
 localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},navigator:{clipboard:{writeText:v=>{copied=v}}}}
function check(code){vm.runInNewContext(script+code,{...env})}
check(`
assert.equal(state.stage,0)
assert.equal($('next').disabled,true)
assert.equal($('board').children.length,keys(current()).length)
assert.ok($('results').hidden)
$('back').click()
assert.equal(side,"back")
for(const k of ['head','legs','whole']){
 $(k).click()
 assert.equal($('board')['data-focus'],k)
 assert.equal(side,'back')
}
$('front').click()
assert.equal(side,"front")
$('tie').click()
assert.equal(answer(0,current()).pick,'tie')
assert.ok(validate(state))
`)
check(`
assert.equal(answer(0,current()).pick,'tie')
for(let m=0;m<2;m++){
 for(let j=0;j<n;j++){
  assert.equal(m,state.stage)
  const i=current(), children=$('board').children,order=answer(m,i).order
  assert.equal(children.length,keys(i).length+m)
  assert.ok($('results').hidden)
  if(m===1)assert.equal(children[0].children[0].src,cases[i].ref)
  for(let a=0;a<order.length;a++){
    const b=children[a+m].children[0]
    assert.equal(b.children[0].children[0].src,cases[i].items[order[a]].front)
    assert.equal(b.tag,'button')
  }
  const want=keys(i)[m]
  if(i===0&&m===1&&n>1)$('tie').click()
  else children[order.indexOf(want)+m].children[0].click()
  assert.equal(answer(m,i).pick,i===0&&m===1&&n>1?'tie':want)
  $('next').click()
 }
}
assert.equal(state.stage,2)
assert.ok(!$('results').hidden)
assert.equal($('table').children.length,3*(n+1))
assert.ok($('summary').value.includes(n+'번'))
assert.ok(validate(state))
const invalid=JSON.parse(JSON.stringify(state))
invalid.groups[0].answers[0].pick=null
assert.ok(!validate(invalid))
assert.equal(validate(null),false)
for(const i of ids){
 go(i)
 const visible=$('board').children.slice(1)
 for(const [j,key] of answer(1,i).order.entries()){
   const a=visible[j].children[0].children[2].children.at(-1)
   assert.equal(a.href,cases[i].items[key].png)
   assert.ok(a.download.endsWith('_'+key+'.png'))
 }
}
$('copy').click();$('save').click()
`)
assert.ok(copied.includes('완성도 / 원화 재현도'))
check(`assert.equal(state.stage,2);assert.ok(!$('results').hidden)
$('again').click()
assert.ok(state.repeated && state.stage===0)
assert.equal($('summary').value,'')
assert.ok($('results').hidden)
for(let a=0;a<2*n;a++){$('tie').click();$('next').click()}
assert.equal(state.stage,2)
assert.ok($('summary').value.includes('결과 확인 후 재평가'))
assert.ok($('summary').value.includes('없어요'))
`)
storage.set([...storage.keys()][0],'{bad')
check(`assert.equal(state.stage,0);assert.ok($('results').hidden)`)
check(`assert.equal(state.stage,0)`)
env.localStorage.setItem=()=>{throw Error('quota')}
check(`assert.equal(canSave,false)`)
saved.text().then(s=>{
 const x=JSON.parse(s)
 assert.equal(x.groups.length,2)
 assert.ok(x.groups.every(g=>g.answers.every(v=>v.pick)))
 console.log('PASS',x.groups[0].answers.length,'scenes; stage isolation, IDs, ties, results, storage, PNG links, text and votes JSON')
})
