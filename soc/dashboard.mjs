const teal='#6de1c2',red='#ff906f',blue='#8cbaff',gold='#edc16b',colors=[teal,blue,gold,'#c29dff']
const names=['Threat map','Quantum inspector','Attack simulator','Benchmarks']
const icons=['M3 12h18M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18M12 3q-8 9 0 18q8-9 0-18','M3 7l9-5 9 5v10l-9 5-9-5zM3 7l9 5 9-5M12 12v10','M3 6h6m4 0h8M3 17h12m4 0h2M9 3h4v6H9zM15 14h4v6h-4z','M4 20V10M11 20V4M18 20v-7']

const cities=[
 ['New York',267,167,'User session'],['Lagos',490,251,'User session'],['London',473,120,'Gateway'],
 ['Frankfurt',523,135,'Endpoint'],['Cape Town',544,367,'Endpoint'],['Mumbai',697,218,'Gateway'],
 ['Tokyo',877,166,'Server'],['Jakarta',786,298,'Gateway'],['Mexico City',197,218,'Endpoint'],
 ['Dubai',633,198,'Server'],['Stockholm',537,90,'Endpoint'],['San Francisco',128,170,'Edge server'],
 ['Singapore',764,266,'Server'],['Sao Paulo',362,344,'Endpoint'],['Seattle',139,125,'Server'],['Sydney',907,374,'Endpoint']]
const land='M36 96L66 70 130 70 176 50 219 61 276 50 329 78 287 96 305 125 340 141 300 152 272 182 258 212 241 194 210 206 219 227 251 242 258 259 223 243 188 226 149 201 116 174 138 136 113 105 75 94 41 110Z M245 255L284 243 330 257 349 279 404 298 379 349 353 362 309 429 291 402 301 355 270 321 250 289Z M319 33L430 23 404 65 349 103 333 76Z M461 148L500 123 518 128 500 107 537 67 581 77 636 65 704 42 783 74 902 71 962 99 908 123 885 111 859 157 825 164 844 192 817 220 781 225 781 252 752 230 759 270 726 205 694 251 668 211 637 199 612 174 574 157 551 170 535 147 497 158 461 169Z M460 182L510 163 554 184 591 227 626 225 594 265 587 307 566 345 535 380 513 341 506 284 482 259 453 262 425 230 431 208Z M568 177L650 207 609 231Z M804 351L838 338 872 318 888 338 901 318 932 364 903 400 862 377 812 386Z M728 264L766 288 812 306 760 297Z M782 266L809 254 822 282 798 290Z M844 277L887 284 910 310 873 299Z M888 141L878 175 858 188 872 159Z M589 345L603 301 610 312 600 344Z M470 135L458 119 465 106 480 130Z M953 407L970 383 962 406 938 428Z M828 220L841 237 835 263 821 242Z'
const fields={
 dur:['Duration','How long this connection lasted.'],spkts:['Packets sent','Packets from the source.'],
 sbytes:['Bytes sent','Total bytes sent by the source.'],rate:['Packet rate','Packets per second across the flow.'],
 dpkts:['Packets returned','Packets from the destination.'],dbytes:['Bytes returned','Total bytes sent back by the destination.'],
 sttl:['Source time to live','This is the packet’s remaining hop limit on the source side. A high value alone doesn’t prove an attack.'],
 ct_dst_sport_ltm:['Repeated port pair','Recent connections to the same destination using the same source port.'],
 dttl:['Destination time to live','Remaining hop limit on the destination side.'],
 tcprtt:['TCP handshake time','Time taken to establish the TCP connection.'],
 ct_dst_src_ltm:['Repeated address pair','Recent connections between this source and destination.'],
 ct_srv_dst:['Repeated service','Recent connections for this service and destination.']
}
const pct=(n,places=2)=>(100*n).toFixed(places)+'%'
const fmt=n=>n.toLocaleString('en-US',{maximumFractionDigits:6})
const score=n=>n<.0001?'<0.0001':n>.9999?'>0.9999':n.toFixed(4)
const bits=i=>i.toString(2).padStart(4,'0')
function value(k,n){
 if(k==='dur'||k==='tcprtt')return n>0&&n<.001?fmt(n*1e6)+' µs':n<1?fmt(n*1000)+' ms':fmt(n)+' s'
 if(k==='rate')return n.toLocaleString('en-US',{maximumFractionDigits:2})+' pkt/s'
 return fmt(n)+(k.endsWith('bytes')?' B':'')
}
const model=o=>o.models['Context hybrid']
const classic=o=>o.models['Context boosting']
const decision=(m,policy='hybrid_quiet')=>m.decisions[policy]
const flagged=o=>decision(model(o)).prediction==='Attack'
const status=o=>flagged(o)?'Flagged':'Cleared'
const outcome=o=>flagged(o)?(o.label?'Attack detected':'False alarm'):(o.label?'Missed attack':'Correctly cleared')
const source=o=>o.test_row?'Test row #'+o.test_row:'Simulated flow'
const dataUrl='https://research.unsw.edu.au/projects/unsw-nb15-dataset'
async function api(path,payload){
 const r=await fetch('/v1/'+path,payload?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}:{cache:'no-store'})
 if(!r.ok)throw Error(r.status===422?'This row is unavailable. Check the test ID and the local dataset.':'Could not load the model or verified data. Check the local SOC server and retry.')
 return r.json()
}
// Reproduce the server's real-valued RY gates, with q0 the most significant bit.
export function stateAt(angles,q){
 let a=[1,...Array(15).fill(0)]
 for(const layer of angles){
 layer.forEach((x,i)=>{const b=8>>i,c=Math.cos(x/2),s=Math.sin(x/2)
 for(let j=0;j<16;j++)if(!(j&b)){let u=a[j],v=a[j|b];a[j]=c*u-s*v;a[j|b]=s*u+c*v}})
 for(let i=0;i<4;i++){const b=8>>i,f=8>>((i+1)%4);a=a.map((_,j)=>a[j&b?j^f:j])}
 }
 let x=0,z=0,b=8>>q
 a.forEach((p,j)=>{x+=p*a[j^b];z+=p*p*(j&b?-1:1)})
 return {vector:[x,0,z],probs:a.map(p=>p*p)}
}

export default function build(R,arena,Motion='div',Sphere){
 const {useState:S,useEffect:E,useRef:ref}=R
 const h=(t,p,...kids)=>R.createElement(t,p,...kids)
 const d=(c,...kids)=>h('div',{className:c},...kids)
 const txt=(s,c='')=>h('span',{className:c},s)
 const p=(...kids)=>h('p',{},...kids)
 const sub=(...kids)=>h('small',{},...kids)
 const b=(...kids)=>h('strong',{},...kids)
 const code=(...kids)=>h('code',{},...kids)
 const hd=s=>h('h2',{},s)
 const row=(...kids)=>d('row',...kids)
 const btn=(text,onClick,c='',extra={})=>h('button',{type:'button',className:c,onClick,...extra},text)
 const pill=(s,kind='')=>txt(s,'pill '+kind)
 const tag=o=>pill(status(o),flagged(o)?'warn':'')
 const heading=(t,description,controls)=>d('heading row',d('',h('h1',{},t),p(description)),controls)
 const icon=i=>h('svg',{width:18,height:18,viewBox:'0 0 24 24',fill:'none',stroke:'currentColor',strokeWidth:1.65,strokeLinejoin:'round',strokeLinecap:'round','aria-hidden':true},h('path',{d:icons[i]}))
 const tabs=(items,selected,set,label)=>h('div',{className:'tabs',role:'group','aria-label':label},...items.map((name,i)=>btn(name,()=>set(i),i===selected?'active':'',{'aria-pressed':i===selected})))
 const details=(summary,...kids)=>h('details',{},h('summary',{},summary),...kids)
 const transitions=Motion==='div'?{}:{initial:{opacity:0},animate:{opacity:1},transition:{duration:.18}}
 function Dialog({close,children,label,drawer}){
  const windowRef=ref(null)
  E(()=>{
   const node=windowRef.current
   node.showModal()
   return ()=>node.close()
  },[])
  return h('dialog',{ref:windowRef,'aria-label':label,className:drawer?'drawer':'modal',onCancel:close,onClick:e=>{if(e.target===e.currentTarget)close()}},
   d('dialogBody',d('row dialogTitle',txt(label,'eyebrow'),btn('×',close,'close',{'aria-label':'Close'})),children))
 }
 function Provenance({demo,close}){
  return h(Dialog,{label:'Data sources',close},hd('What am I looking at?'),
   p('The map replays selected connections from UNSW-NB15, a lab dataset of ordinary traffic and generated attacks. Each marker represents one test record. Cities, routes and device roles are visual aids.'),
   d('note',b(demo.verified?'Test file verified locally':'Saved examples only'),p(demo.verified?'The server checked the test file against the project’s SHA-256 checksum. Enter any row from 1 to '+fmt(demo.test_rows)+' to score it again.':'The full file is unavailable. You can still inspect the five test examples stored with the project.'),demo.verified&&code(demo.test_sha256)),
   hd('How we check a prediction'),p('The model receives 12 measurements. The row ID, city, protocol name and known attack label stay out of scoring. We compare the result with the label afterwards.'),
   p('The simulator creates its own network, user and system scenarios. No live activity is collected. All qubits are simulated on this computer.'),
   h('a',{href:dataUrl,target:'_blank',rel:'noreferrer'},'UNSW-NB15 dataset and credits ↗'))
 }
 function Search({demo,inspect,initial}){
  const [id,edit]=S(String(initial||399)),[busy,wait]=S(false),[error,set]=S('')
  E(()=>{if(initial)edit(String(initial));set('')},[initial])
  async function lookup(e){
   e.preventDefault()
   if(busy)return
   wait(true);set('')
   try{inspect(await api('replay',{number:Number(id)}),true)}
   catch(ex){set(ex.message)}finally{wait(false)}
  }
  return h('form',{className:'search',onSubmit:lookup},
   h('label',{},'Test row',demo.verified?h('input',{type:'number',value:id,min:1,max:demo.test_rows,required:true,onChange:e=>edit(e.target.value),title:'Choose a row from 1 to '+fmt(demo.test_rows)}):
   h('select',{value:id,onChange:e=>edit(e.target.value)},...demo.sample.map(o=>h('option',{key:o.test_row,value:o.test_row},o.test_row)))),
   h('button',{type:'submit',className:'primary',disabled:busy},busy?'Scoring…':'Inspect row →'),
   error&&h('small',{role:'alert'},error))
 }
 function Inputs({flow,all=true}){
  const keys=all?Object.keys(fields):flow.circuit.input_fields
  return d('inputs',...keys.map(k=>d('measure',row(b(fields[k][0]),code(value(k,flow.record[k]))),sub(fields[k][1]+' ('+k+')'))))
 }
 function Decision({m,name,policy='hybrid_quiet'}){
  const cut=decision(m,policy),alert=cut.prediction==='Attack'
  return d('decision '+(alert?'raised':''),row(b(name),txt(alert?'Flagged':'Cleared','result')),
   d('meter',h('i',{style:{width:pct(m.score)}}),h('em',{style:{left:pct(cut.threshold)}})),
   row(code('Score '+score(m.score)),sub('Cutoff '+score(cut.threshold))))
 }
 function Causes({flow,limit=3}){
  const info=flow.hybrid_explanation
  const effects=info.contributions.slice(0,limit)
  return d('causes',...effects.map(({feature:k,contribution:x,reference:r,value:v})=>
   d('cause',d('',b(fields[k][0]),sub('Reference '+value(k,r)+' → Flow '+value(k,v))),h('code',{className:x>0?'hot':'cool'},(x>0?'+':'')+x.toFixed(3)))),
   sub('Compared with '+info.reference_source+'. Positive values push toward an alert. The three largest changes are shown.'))
 }
 function Truth({flow,blind=false}){
  const [show,set]=S(!blind)
  if(!flow.test_row)return p('Synthetic example. There is no known label for this input.')
  return show?d('truth',txt(outcome(flow),flagged(flow)===Boolean(flow.label)?'cool':'hot'),txt('Dataset label · '+flow.family)):
   btn('Reveal dataset label',()=>set(true),'outline reveal')
 }
 function Drawer({node,close,inspect}){
  const o=node.flow,r=o.record
  return h(Dialog,{drawer:true,label:'Flow details',close},
   row(h('h1',{},node.city),tag(o)),p(node.type+' · Simulated location'),
   d('flowline',b('UNSW-NB15  /  #'+o.test_row),code((o.protocol||'').toUpperCase())),
   hd('What happened?'),p('The source sent '+fmt(r.sbytes)+' bytes in '+fmt(r.spkts)+' packet'+(r.spkts===1?'':'s')+'. '+(r.dpkts?'The destination returned '+fmt(r.dbytes)+' bytes.':'No reply was recorded.')+' Duration was '+value('dur',r.dur)+'.'),
   h(Decision,{m:model(o),name:'Hybrid detector'}),sub('A score at or above the cutoff triggers a flag.'),h(Truth,{flow:o}),
   btn('Explain this decision →',()=>inspect(o),'primary full'),
   hd('What influenced the score?'),h(Causes,{flow:o}),
   details('View all 12 measurements',h(Inputs,{flow:o})),
   p('These test rows have no linked login or host logs. Explore those signals in the simulator.'))
 }
 function MapView({demo,inspect,nav}){
  const [tick,set]=S(0),[play,run]=S(()=>!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches),[zoom,scale]=S(1),[focus,center]=S([500,235]),[filter,change]=S(0),[selected,select]=S(null)
  const events=demo.sample.map((flow,i)=>{
   const [city,x,y,type]=cities[i]
   return {city,x,y,type,flow,i,attack:flagged(flow)}
  })
  const visible=events.filter(n=>!filter||(filter===1?n.attack:!n.attack))
  const current=visible[tick%visible.length],node=events[selected]
  const active=play&&!node
  E(()=>{if(!active)return;const id=setInterval(()=>set(t=>t+1),5200);return()=>clearInterval(id)},[active])
  const open=n=>select(n.i)
  const [cx,cy]=focus
  const chooseFilter=f=>{change(f);set(0);scale(1)}
  const paths=visible.map(n=>{
   const to=events[events.length===5?(n.i+2)%5:([2,5,12,11,2,6,11,5,13,6,0,5,15,0,2,5][n.i])%events.length]
   const path='M'+n.x+' '+n.y+' Q'+(n.x+to.x)/2+' '+Math.max(2,Math.min(n.y,to.y)-Math.min(132,Math.abs(n.x-to.x)*.3+36))+' '+to.x+' '+to.y
   const color=n.attack?red:teal,hot=current===n
   return h('g',{key:n.i},h('path',{d:path,stroke:color,fill:'none',opacity:hot?1:n.attack?.53:.34,strokeWidth:hot?2.4:1.25}),
    active&&h('circle',{r:hot?4:2.4,fill:color,filter:'url(#glow)'},h('animateMotion',{path,dur:(2.6+n.i%4)+'s',repeatCount:'indefinite',begin:-n.i+'s'})))
  })
  const metrics=demo.metrics['Context hybrid'].hybrid_quiet
  const stat=(label,num,explain)=>d('stat',txt(label),b(num),sub(explain))
  const focusPoint=zoom>1?focus:[current.x,current.y]
  const zoomIn=()=>{center(focusPoint);scale(Math.min(2.5,zoom+.5))}
  const loc=n=>n.city+' · #'+n.flow.test_row
  const queue=events.slice(0,5)
  const next=()=>{set(t=>t+1);run(false)}
  return d('',
   heading('Threat map','Choose a node or enter a test row to see how the model decided.',h(Search,{demo,inspect})),
   d('split',
    d('panel atlas',
     d('row panelhead',hd('Network topology'),tabs(['All '+events.length,'Flagged','Cleared'],filter,chooseFilter,'Filter map')),
     h('svg',{className:'world',viewBox:[Math.max(0,Math.min(1000-1000/zoom,cx-500/zoom)),Math.max(0,Math.min(470-470/zoom,cy-235/zoom)),1000/zoom,470/zoom].join(' '),role:'group','aria-label':'Illustrative routes. Select a node to inspect its test record.'},
      h('defs',{},h('pattern',{id:'dots',width:5,height:5,patternUnits:'userSpaceOnUse'},h('circle',{cx:2,cy:2,r:1.65,fill:'#507484'})),h('filter',{id:'glow',x:'-200%',y:'-200%',width:'500%',height:'500%'},h('feGaussianBlur',{stdDeviation:3,result:'blur'}),h('feMerge',{},h('feMergeNode',{in:'blur'}),h('feMergeNode',{in:'SourceGraphic'})))),
 h('path',{d:land,fill:'url(#dots)'}),...paths,

      ...visible.map(n=>h('g',{key:'n'+n.i,role:'button',tabIndex:0,'aria-label':loc(n),onClick:()=>open(n),onKeyDown:e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();open(n)}},transform:'translate('+n.x+' '+n.y+')',className:'node',color:n.attack?red:teal},
       h('title',{},loc(n)+' · '+status(n.flow)),h('circle',{r:17,fill:'currentColor',opacity:.13}),
       current===n&&h('circle',{r:20,stroke:'#faf6de',fill:'none',strokeWidth:1.6,strokeDasharray:'4 3'}),
       h('circle',{r:10,stroke:'currentColor',fill:'#0e1b21',opacity:.9}),
       h('circle',{r:5,fill:'currentColor',filter:'url(#glow)'}),
       (current===n||![3,9,12,14].includes(n.i))&&h('text',{y:[10,12,14].includes(n.i)?-18:30,textAnchor:'middle'},n.city)))),
     d('zoom',btn('+',zoomIn,'',{disabled:zoom===2.5,'aria-label':'Zoom in on replay node'}),btn('−',()=>scale(Math.max(1,zoom-.5)),'',{disabled:zoom===1,'aria-label':'Zoom out'}),btn('⌖',()=>{scale(1);center([500,235])},'',{'aria-label':'Reset map'})),
     d('legend',txt('●  Flagged','hot'),txt('●  Cleared','cool'),sub(visible.length+' test flows · Locations and routes are illustrative'))),
    d('panel feed',
     d('row panelhead',hd('Flow replay'),d('tools',btn(active?'Ⅱ':'▶',()=>run(!play),'control',{'aria-label':play?'Pause replay':'Resume replay',title:play?'Pause replay':'Resume replay'}),btn('→',next,'control',{'aria-label':'Next flow',title:'Next flow'}))),
     d('feature',row(txt('ROW #'+current.flow.test_row,'eyebrow'),sub(String(tick%visible.length+1).padStart(2,'0')+' / '+visible.length)),row(h('h3',{},current.city),tag(current.flow)),
      p((current.flow.protocol||current.type).toUpperCase()+'  ·  '+fmt(current.flow.record.sbytes)+' bytes sent  ·  '+value('dur',current.flow.record.dur)),
      btn('Review flow →',()=>open(current),'textbtn')),
     d('shortcuts',txt('Cases to explore','eyebrow'),...queue.map((n,i)=>btn(d('case',txt('#'+n.flow.test_row,'id'),b(['Models disagree','Normal traffic','Detected attack','False alarm','Missed attack'][i]),txt('›')),()=>open(n),'casebtn'))))),
   d('row section',hd('Full test results'),btn('Compare models →',()=>nav(3),'textbtn')),
   d('stats',stat('Test flows',fmt(demo.test_rows),'UNSW-NB15 · All rows'),stat('Attack detection',pct(metrics.recall),fmt(metrics.tp)+' of '+fmt(demo.test_attacks)+' attacks'),stat('False alarm rate',pct(metrics.false_positive_rate),fmt(metrics.fp)+' of '+fmt(metrics.fp+metrics.tn)+' normal flows'),stat('Accuracy',pct(metrics.accuracy),'Hybrid model · Quiet policy')),
   d('panel queue',d('row panelhead',hd('Replay records'),sub('Curated examples · '+visible.length+' shown')),
    d('scroll',h('table',{},h('thead',{},h('tr',{},...['Test row','Map alias','Bytes sent','Packets/s','Hybrid score','Decision','Dataset label','Outcome'].map(s=>h('th',{key:s},s)))),
     h('tbody',{},...visible.map(n=>h('tr',{key:n.i,onClick:()=>open(n)},...[btn('#'+n.flow.test_row,()=>open(n),'textbtn'),n.city,fmt(n.flow.record.sbytes),fmt(n.flow.record.rate),score(model(n.flow).score),tag(n.flow),n.flow.family,outcome(n.flow)].map((v,i)=>h('td',{key:i},v)))))))),
   node&&h(Drawer,{node,close:()=>select(null),inspect}))
 }
 function Orb({vector:v,turn}){
  const project=([x,y,z])=>{let a=x*Math.cos(turn)+y*Math.sin(turn),depth=y*Math.cos(turn)-x*Math.sin(turn);return [170+126*a,170-126*(z*.92-depth*.39)]}
  const point=project(v)
  return h('svg',{viewBox:'0 0 340 340',height:'100%',width:'100%','aria-label':'Bloch sphere, zero above and one below',role:'img'},
    h('circle',{cx:170,cy:170,r:126,fill:'#112f35',stroke:'#599997'}),
    ...Array.from({length:17},(_,i)=>h('polyline',{key:i,fill:'none',stroke:i===12?'#75b8ae':'#3a696f',strokeWidth:i===12?1.5:.8,points:Array.from({length:81},(_,j)=>{
     const a=j*Math.PI/40,b=i*Math.PI/10
     return project(i<10?[Math.cos(a)*Math.cos(b),Math.cos(a)*Math.sin(b),Math.sin(a)]:[Math.cos(a)*Math.sin((i-8)*Math.PI/8),Math.sin(a)*Math.sin((i-8)*Math.PI/8),Math.cos((i-8)*Math.PI/8)]).join(',')
    }).join(' ')})),
    h('path',{d:'M170 37V303',stroke:'#8abdbc',strokeDasharray:'4 4'}),
    ...['|0⟩','|1⟩'].map((s,i)=>h('text',{x:170,y:i?325:26,fill:'#c6dadc',fontSize:17,textAnchor:'middle'},s)),
    h('circle',{cx:170,cy:170,r:4,fill:'#fff'}),
    h('line',{x1:170,y1:170,x2:point[0],y2:point[1],stroke:gold,strokeWidth:3}),
    h('circle',{cx:point[0],cy:point[1],r:12,fill:gold,opacity:.2}),h('circle',{cx:point[0],cy:point[1],r:6,fill:gold}))
 }
 function Circuit({flow}){
  const [q,setQ]=S(0),[turn,spin]=S(.62),[stage,setStage]=S(3),[picked,choose]=S(null)
  const c=flow.circuit
  const state=stateAt(c.ry_radians.slice(0,Math.min(stage,2)),q)
  const probs=stage>=2?c.basis_probabilities:state.probs
  const peak=probs.indexOf(Math.max(...probs)), index=picked??peak
  const chanceOne=probs.reduce((s,x,i)=>s+((i&(8>>q))?x:0),0)
  const inputs=[c.input_fields[q],c.input_fields[q+4]]
  const notes=[
   'Eight of the 12 measurements enter the circuit. Before encoding, the four qubits all read 0. The other four measurements go straight to the hybrid model.',
   'Each of the first four measurements sets a rotation using a scale and offset learned in training. Four controlled flips then link the qubits in a ring.',
   'A second round adds the next four measurements and links the qubits again. The simulator now gives a probability for each of the 16 possible four-bit readings.',
   'The hybrid model uses 12 traffic measurements plus 16 patterns from the circuit. The heights below show how likely each pattern is, not the chance of an attack.'
  ]
  const step=i=>{setStage(i);choose(null)}
  return d('panel circuit',row(hd('Inside the circuit'),txt('4 SIMULATED QUBITS','eyebrow')),
   tabs(['1  Input','2  Encode','3  Combine','4  Decide'],stage,step,'Circuit stage'),
   p(notes[stage]),
   d('visual',d('',
    h('div',{className:'orb',role:'slider','aria-label':'Rotate Bloch sphere','aria-valuemin':0,'aria-valuemax':360,'aria-valuenow':Math.round((turn*180/Math.PI%360+360)%360),tabIndex:0,
      onPointerDown:e=>e.currentTarget.setPointerCapture(e.pointerId),onPointerMove:e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))spin(t=>t+e.movementX*.015)},
      onKeyDown:e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();spin(a=>a+(e.key==='ArrowRight'?.2:-.2))}}},
      h(Sphere||Orb,{turn,vector:state.vector})),
    sub('Bloch sphere · Drag to rotate')),
    d('qubit',tabs(['q0','q1','q2','q3'],q,setQ,'Select a qubit'),
     b('Reading qubit '+q),
     d('bitrow',code('0'),h('progress',{max:1,value:Math.max(0,1-chanceOne)}),code(pct(Math.max(0,1-chanceOne),1))),
     d('bitrow',code('1'),h('progress',{max:1,value:Math.min(1,chanceOne)}),code(pct(Math.min(1,chanceOne),1))),
     p('The gold point shows one qubit. Higher means a 0 is more likely. Dragging changes only your view.'))),
   row(hd('Possible readings'),code(bits(index)+'  ·  '+pct(probs[index]))),
   d('bars',...probs.map((v,i)=>btn(h(R.Fragment,{},h('i',{style:{height:pct(v/Math.max(...probs))}}),sub(bits(i))),()=>choose(i),index===i?'selected':'',
    {title:bits(i)+' · '+pct(v),'aria-label':bits(i)+' probability '+pct(v),'aria-pressed':i===index,onMouseEnter:()=>choose(i),onFocus:()=>choose(i)}))),
   p('Each digit is one qubit, from q0 to q3. In 1,000 measurements, expect '+(probs[index]>0&&probs[index]<.001?'fewer than one occurrence':'about '+fmt(Math.round(1000*probs[index]))+' occurrences')+' of '+bits(index)+'. The bars show circuit readings. The hybrid score determines the alert.'),
   details('Qubit inputs and gate angles',p('The selected qubit receives these inputs. Rotation angles are in radians.'),
    ...inputs.map((k,i)=>d('pair',d('',b('Round '+(i+1)+' · '+fields[k][0]),sub(value(k,flow.record[k]))),code('RY '+c.ry_radians[i][q].toFixed(4)))),
    p('Controlled flips after each round'),code('q0 → q1    q1 → q2    q2 → q3    q3 → q0'),
    p('Final standalone variational quantum classifier (VQC) score'),code(score(c.standalone_vqc_score))))
 }
 function Inspector({flow,inspect,demo,nav,blind,runId}){
  const m=model(flow),cut=decision(m),base=classic(flow),top=flow.hybrid_explanation.contributions[0]
  const wrong=flow.test_row&&flagged(flow)!==Boolean(flow.label)
  const disagree=cut.prediction!==decision(base).prediction
  const family=flow.test_row?'UNSW-NB15 · '+source(flow):'Sandbox · '+flow.scenario
  return d('',
   heading(family,'Follow the measurements through the model or score another row.',h(Search,{demo,inspect,initial:flow.test_row})),
   d('split analysis',
    d('panel padded verdict',row(hd('Hybrid decision'),tag(flow)),
     h('h3',{},flagged(flow)?'This flow crossed the alert cutoff.':'This flow stayed below the alert cutoff.'),
     p('The source sent '+fmt(flow.record.sbytes)+' bytes in '+value('dur',flow.record.dur)+'. '+(disagree?'The models disagree on whether to flag it.':'Both models reached the same decision.')),
     h(Decision,{m,name:'Quantum features + traffic'}),
     h(Decision,{m:base,name:'Classical boosting'}),
     p('The tick marks each model’s own cutoff. Scores are ranking signals, not attack probabilities.'),
     h(Truth,{flow,blind,key:runId}),
     !blind&&wrong&&p('This is an example of a model error. Compare the outcome with the other test cases.'),
     hd('What moved the hybrid score?'),p(b(fields[top.feature][0]+' had the largest effect. '),fields[top.feature][1]),h(Causes,{flow}),
     details('How the comparison works',p('We start from a known normal training flow. We replace its measurements with this flow’s values in every combination and average each field’s effect. This is a Shapley attribution against one reference. It explains the score change without proving what caused the traffic.')),
     details('All 12 traffic measurements',h(Inputs,{flow}))),
    h(Circuit,{flow,key:runId})),
   d('row section',btn('← Back to '+(flow.test_row?'map':'simulator'),()=>nav(flow.test_row?0:2),'outline'),btn('Compare models →',()=>nav(3),'textbtn')))
 }
 function Linked({demo}){
  const sample=demo.incident,caseData=sample.linked
  const labels={outbound_mb:'Data sent (MB)',cpu_pct:'CPU use (%)',process_starts:'Programs started',failed_logins:'Failed logins',resources_accessed:'Resources accessed'}
  return d('panel padded space',row(hd('Why user and system activity matter'),pill('Separate synthetic case','gold')),
   p('In this example a flow on its own has '+sample.network_only.toLowerCase()+' priority. Adding login and host signals from the same time window changes the priority to '+caseData.priority.toLowerCase()+'.'),
   d('split equal',...caseData.activity.map(a=>d('signal',row(b(a.kind==='user'?'User behaviour':'System activity'),sub('Baseline → Observed')),
    ...a.signals.map(s=>d('pair',labels[s.feature]||s.feature,code(fmt(s.baseline)+' → '+fmt(s.value))))))))
 }
 const presets={'DDoS':[64,86000,3,2],'Zero-day':[1340,540,90,6],'Insider threat':[975,28,12,18]}
 function Sandbox({demo,inspect,session,setSession}){
  const {values,result}=session
  const [busy,step]=S(-1),[error,fail]=S('')
  const scenario=Object.keys(presets).find(k=>presets[k].every((x,i)=>x===values[i]))||'Custom'
  const change=v=>{setSession({values:v,result:null});fail('')}
  async function go(){
   const [size,rate,entropy,login]=values
   const n=Math.max(2,Math.round(rate*.25)),record={...demo.sample[0].record,spkts:n,sbytes:n*size,rate,dur:(n+7)/rate,dpkts:8,ct_dst_sport_ltm:Math.max(1,Math.round(40*(1-entropy/100)))}
   setSession({values,result:null});fail('');step(0)
   try{
    const delay=()=>new Promise(r=>setTimeout(r,300))
    await delay();step(1)
    const response=await api('network/compare',{record,explain:true})
    step(2);await delay()
    const activity=Array.from({length:21},(_,i)=>['user','sandbox',new Date(Date.UTC(2026,0,1,0,i*15)).toISOString(),i===20?login:0,1,5,'','','',''].join(','))
    const review=await api('incident',{network_policy:'hybrid_quiet',flow:{observed_at:'2026-01-01T05:00:00Z',user:'sandbox',record},activity_csv:['kind,entity,start,failed_logins,successful_logins,resources_accessed,cpu_pct,memory_pct,process_starts,outbound_mb',...activity].join('\n')})
    step(3);await delay();setSession({values,result:{record,...response,review,scenario}})
   }catch(e){fail(e.message)}finally{step(-1)}
  }
  const disabled=busy>=0
  return d('',heading('Attack simulator','Change one input at a time and see what the detector flags. No network traffic is sent.',pill('Synthetic inputs','gold')),
   d('split equal',d('panel padded',row(hd('Scenario'),btn('Reset',()=>change(presets.DDoS),'textbtn',{disabled})),
    d('tabs space',...Object.keys(presets).map(k=>btn(k,()=>change(presets[k]),scenario===k?'active':'',{disabled,'aria-pressed':scenario===k}))),
    p({'DDoS':'Many small packets at a high rate. Try lowering the rate and run again.','Zero-day':'An unfamiliar combination of values. This preset cannot establish detection of a new exploit.','Insider threat':'A burst of failed logins alongside a low packet rate. Compare the network verdict and review priority.',Custom:'Custom inputs. Run again to see the updated result.'}[scenario]),
    ...['Packet size · bytes','Packet rate · per second','Port variety · %','Extra failed logins · 15 min'].map((k,i)=>h('label',{className:'slider',key:k},row(k,code(fmt(values[i]))),h('input',{type:'range',min:[40,1,0,0][i],max:[1500,100000,100,24][i],value:values[i],disabled,onChange:e=>change(values.map((a,j)=>i===j?+e.target.value:a))}))),
    btn(disabled?'Scoring…':'Run simulation →',go,'primary full',{disabled}),
    details('How these inputs are used',p('The simulator borrows the remaining fields from test row 399. Port variety approximates a lower count of repeated ports. Failed logins affect review priority independently of the network score. The preset names describe scenarios, not confirmed attack types.'))),
    d('panel padded',hd('Classification steps'),...['Create a synthetic flow','Compute 16 quantum probabilities','Compare the two network scores','Check login history for review priority'].map((k,i)=>d('step '+(busy===i?'now':result||busy>i?'done':''),code(result||busy>i?'✓':'0'+(i+1)),k)),
     h('div',{'aria-live':'polite'},error?h('p',{role:'alert'},error):result?d('',
      row(hd('Network decision'),tag(result)),p('Combined review priority · '+result.review.priority+' (network and login history).'),
      h(Decision,{m:model(result),name:'Hybrid detector'}),h(Decision,{m:classic(result),name:'Classical boosting'}),
      btn('Explain this decision →',()=>inspect(result),'primary full')):p(disabled?'Running local models…':'Choose a scenario and select Run simulation to see the network verdict and the combined review priority.')))),
   h(Linked,{demo}))
 }
 function Arena({demo}){
  const keys=Object.keys(arena),[enabled,set]=S(keys),[which,choose]=S(keys[0]),[level,setLevel]=S(1)
  const series=keys.map((k,i)=>({...arena[k],k,color:colors[i]})).filter(m=>enabled.includes(m.k))
  const metric=arena[which],policy=['hybrid_recall','hybrid_quiet','hybrid_strict'][level]
  const chartAxes=['F1','Recall','Precision','Accuracy','Specificity']
  const xy=(j,r)=>[180+Math.sin(j*2*Math.PI/5)*r,143-Math.cos(j*2*Math.PI/5)*r]
  const poly=r=>chartAxes.map((_,i)=>xy(i,r).join(',')).join(' ')
  const best=series.reduce((a,m)=>m.accuracy>a.accuracy?m:a)
  const toggle=k=>{
   const next=enabled.includes(k)?enabled.filter(v=>v!==k):enabled.concat(k)
   if(next.length){set(next);choose(next.includes(k)?k:next.includes(which)?which:next[0])}
  }
  function table(models){
   return d('scroll',h('table',{},h('thead',{},h('tr',{},...['Model','Accuracy','Attacks caught','False alarm rate','False alarms','Misses','F1'].map(k=>h('th',{key:k},k)))),
    h('tbody',{},...models.map(m=>h('tr',{key:m.k},h('td',{style:{color:m.color}},b(m.k)),...[pct(m.accuracy),pct(m.recall),pct(m.false_positive_rate),fmt(m.fp),fmt(m.fn),pct(m.f1)].map((s,i)=>h('td',{key:i},s)))))))
  }
  return d('',heading('Model benchmarks','UNSW-NB15 · '+fmt(demo.test_rows)+' test flows including '+fmt(demo.test_attacks)+' labelled attacks.'),
   d('panel',d('row panelhead',hd('Map detector · 12 traffic fields'),tabs(['High recall','Quiet','Strict'],level,setLevel,'Compare saved policies')),
    table(['Context hybrid','Context boosting'].map((key,i)=>({...demo.metrics[key][policy],k:i?'Classical boosting':'Hybrid detector',color:colors[i]}))),
    d('foot',p(level===1?'The map uses Quiet. Compare this setting with Strict to see how many more attacks slip through when the detector raises fewer alerts.':'This comparison changes the saved cutoff for each model here. The map stays on Quiet.'))),
   d('row section',hd('Standalone models · 8 traffic fields'),sub('Select models to include in the charts')),
   d('toggles',...keys.map((k,i)=>btn((enabled.includes(k)?'✓  ':'+  ')+k,()=>toggle(k),'outline',{'aria-pressed':enabled.includes(k),disabled:enabled.length===1&&enabled.includes(k),style:{color:enabled.includes(k)?colors[i]:undefined}}))),
   d('panel space',table(series),d('foot',p((series.length>1?best.k+' leads the selection with '+pct(best.accuracy)+' accuracy. ':'')+'VQC means variational quantum classifier. These models share eight inputs and the same test split. The hybrid above also uses four extra fields.'))),
   d('split equal',
    d('panel padded',hd('Detection vs false alarms'),p('The ROC curve shows how detection changes as the cutoff moves. Closer to the top left is better.'),
     h('svg',{viewBox:'0 0 360 260',className:'chart',role:'img','aria-label':'ROC curves. Horizontal axis false alarm rate. Vertical axis attack detection rate.'},
      ...[0,.25,.5,.75,1].flatMap(v=>[h('path',{d:'M40 '+(215-199*v)+'h280 M'+(40+280*v)+' 16v199',stroke:'#263e44'}),h('text',{x:4,y:218-199*v},pct(v,0)),h('text',{x:40+280*v,y:234,textAnchor:'middle'},pct(v,0))]),
      h('path',{d:'M40 215L320 16',stroke:'#667e83',strokeDasharray:'4 6'}),
      ...series.map(m=>h('polyline',{key:m.k,stroke:m.color,strokeWidth:2,fill:'none',points:m.roc.map(([x,y])=>[40+280*x,215-y*199].join(',')).join(' ')})),
      h('text',{x:131,y:255},'False alarm rate →')),sub('Vertical axis · Share of attacks detected')),
    d('panel padded',hd('Detection profile'),p('Further out is better. F1 balances how many attacks are found with how many alerts are correct.'),
     h('svg',{viewBox:'0 0 360 270',className:'chart',role:'img','aria-label':'Detection profile of selected models'},
      ...[25,50,75,100].map(r=>h('polygon',{points:poly(r),fill:'none',stroke:'#344e51'})),
      ...chartAxes.map((a,i)=>h('text',{x:xy(i,132)[0],y:xy(i,132)[1]+4,textAnchor:'middle'},a)),
      ...series.map(m=>h('polygon',{stroke:m.color,strokeWidth:2,fill:m.color+'14',points:[m.f1,m.recall,m.precision,m.accuracy,1-m.false_positive_rate].map((v,i)=>xy(i,v*100).join(',')).join(' ')}))),
     sub('Specificity · Share of normal flows correctly cleared'))),
   d('split equal space',d('panel padded',row(hd('Confusion matrix'),h('select',{'aria-label':'Confusion matrix model',onChange:e=>choose(e.target.value),value:which},...series.map(m=>h('option',{key:m.k},m.k)))),
    d('matrix',...['tp','fp','fn','tn'].map((k,i)=>d(i===0||i===3?'good':'bad',['Attacks detected','False alarms','Attacks missed','Correctly cleared'][i],h('h3',{},fmt(metric[k]))))),
    code('F1 '+pct(metric.f1)+'  /  AUC '+metric.auc.toFixed(4)+'  /  Precision '+pct(metric.precision))),
    d('panel padded',hd('Inference time'),...series.map(m=>d('timing',row(m.k,code(m.ms.toFixed(2)+' ms')),h('div',{style:{height:5,background:m.color,width:pct(m.ms/Math.max(...series.map(a=>a.ms)))}}))),
     sub('Median of 9 CPU batches of 512 flows. Excludes model loading. Shorter is faster.'))),
   d('panel padded',hd('What if an attack family was absent from training?'),p('Separate test with one family held out at a time. The models still saw other attacks. This measures generalisation across nine known families.'),
    ...Object.entries(demo.family_holdouts).map(([key,m])=>d('pair',b(key),code(pct(m.pooled_recall)+' caught · weakest on '+m.lowest_recall_family))),
    details('Compare withheld families',...Object.entries(demo.family_holdouts).map(([key,m])=>d('space',b(key),...Object.entries(m.families).map(([k,f])=>d('pair',k,code(fmt(f.tp)+' / '+fmt(f.tp+f.fn)+' detected · '+pct(f.recall))))))))
   )
 }
 return function Dashboard(){
  const [page,setPage]=S(0),[demo,load]=S(null),[chosen,pick]=S(null),[error,set]=S(''),[about,show]=S(false)
  const [session,setSession]=S({values:presets.DDoS,result:null})
  const nav=i=>{setPage(i);window.scrollTo(0,0)}
  E(()=>{api('replay').then(x=>{load(x);pick({flow:x.sample[0],blind:false})}).catch(e=>set(e.message))},[])
  const inspect=(flow,blind=false)=>{pick(previous=>({flow,blind,runId:(previous?.runId||0)+1}));nav(1)}
  return h('main',{},h('header',{},d('bar',btn(h(R.Fragment,{},h('svg',{width:32,height:36,viewBox:'0 0 34 36'},h('path',{d:'M17 2 31 8 29 24 17 34 5 24 3 8Z',stroke:teal,fill:'#123734',strokeWidth:2}),h('path',{d:'M22 17a5 5 0 1 1-10 0 5 5 0 1 1 10 0M18 19l6 6',stroke:teal,strokeWidth:2.5,fill:'none'})),'QShield'),()=>nav(0),'logo'),
   h('nav',{'aria-label':'Main navigation'},...names.map((n,i)=>btn(h(R.Fragment,{},icon(i),n),()=>nav(i),i===page?'current':'',{'aria-current':i===page?'page':undefined}))),
   btn(h(R.Fragment,{},txt('●',demo?'cool':'gold'),demo?'UNSW-NB15  ⓘ':error?'Data offline':'Loading…'),()=>show(true),'status',{disabled:!demo,title:'What data is this?'}))),
   h(Motion,{className:'content',key:page,...transitions},!demo||!chosen?d('panel padded space',hd(error?'Couldn’t load the replay':'Preparing the replay'),p(error||'Checking the saved network examples and calculating model explanations…'),error&&btn('Retry',()=>location.reload(),'outline')):h([MapView,Inspector,Sandbox,Arena][page],{...chosen,inspect,demo,nav,session,setSession})),
   h('footer',{},'QShield    /    WoxHack 2.2     ·     Offline evaluation     ·     Simulated qubits',demo&&btn('Data sources & method ↗',()=>show(true),'textbtn')),
   about&&h(Provenance,{demo,close:()=>show(false)}))
 }
}
