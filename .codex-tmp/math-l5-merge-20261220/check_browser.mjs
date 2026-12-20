import fs from 'node:fs';
const work = 'D:/data_recipe_research/.codex-tmp/math-l5-merge-20261220';
const port = fs.readFileSync(work+'/chrome-cdp/DevToolsActivePort','utf8').split('\n')[0];
const pages=await (await fetch('http://127.0.0.1:'+port+'/json')).json();
const ws=new WebSocket(pages.find(x=>x.type==='page').webSocketDebuggerUrl);
await new Promise(r=>ws.onopen=r);
let id=0;
const pending=new Map();
ws.onmessage=({data})=>{
  const x=JSON.parse(data);
  if(pending.has(x.id)){
    const [resolve,reject]=pending.get(x.id);pending.delete(x.id);
    x.error?reject(Error(JSON.stringify(x.error))):resolve(x.result);
  }
};
function command(method,params={}) {
  return new Promise((resolve,reject)=>{
    const n=++id; pending.set(n,[resolve,reject]); ws.send(JSON.stringify({id:n,method,params}));
  });
}
async function evaluate(expression) {
  const result=await command('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
  if(result.exceptionDetails)throw Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}
await command('Page.enable');
await command('Emulation.setDeviceMetricsOverride',{width:430,height:1500,deviceScaleFactor:1,mobile:false});
await command('Page.navigate',{url:'file:///D:/data_recipe_research/math_L5_report_combined.html'});
await new Promise(r=>setTimeout(r,800));
console.log('mobile',await evaluate("({width:innerWidth,body:document.body.scrollWidth,doc:document.documentElement.scrollWidth,visible:[...document.querySelectorAll('.view')].filter(x=>getComputedStyle(x).display!=='none').map(x=>x.id)})"));
const checks=await evaluate("(()=>{const result=[]; for(const input of document.querySelectorAll('#keyrates input')){input.click(); const views=[...document.querySelectorAll('.view')].filter(x=>getComputedStyle(x).display!=='none'); result.push({id:input.id,ok:views.length===1&&views[0].id===input.getAttribute('aria-controls'),rows:views[0]?.querySelectorAll('tbody tr').length});} document.querySelector('#tab-pass_at_4').click(); return result;})()");
if(checks.some(x=>!x.ok||x.rows!==9))throw Error(JSON.stringify(checks));
console.log('metric toggles', checks.length);
fs.writeFileSync(work+'/mobile-emulated.png',Buffer.from((await command('Page.captureScreenshot',{format:'png',captureBeyondViewport:false})).data,'base64'));
await command('Emulation.setDeviceMetricsOverride',{width:1440,height:1450,deviceScaleFactor:1,mobile:false});
await evaluate("document.querySelector('#tab-base_eos_rate').click(); document.querySelector('#subjects details').open=true;");
fs.writeFileSync(work+'/base-eos.png',Buffer.from((await command('Page.captureScreenshot',{format:'png',captureBeyondViewport:false})).data,'base64'));
await evaluate("document.querySelector('#tab-pass_at_4').click(); document.querySelector('#details').scrollIntoView();");
fs.writeFileSync(work+'/detail.png',Buffer.from((await command('Page.captureScreenshot',{format:'png',captureBeyondViewport:false})).data,'base64'));
await command('Browser.close');
ws.close();
