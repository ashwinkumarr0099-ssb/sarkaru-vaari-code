async function forward(req) {
 const url=new URL(req.url)
 const origin=req.headers.get('origin')
 if(origin && new URL(origin).host!==req.headers.get('host')) return new Response(null,{status:403})
 try{
 const res=await fetch('http://127.0.0.1:8765'+url.pathname,{method:req.method,headers:{'Content-Type':'application/json'},body:req.method==='POST'?await req.text():undefined,cache:'no-store'})
 return new Response(res.body,{status:res.status,headers:{'Content-Type':'application/json'}})
 }catch{return Response.json({error:'Start soc_server.py'},{status:503})}
}
export {forward as GET,forward as POST}
