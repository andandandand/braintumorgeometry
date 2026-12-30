const {chromium}=require('playwright'),{pathToFileURL}=require('url'),path=require('path'),fs=require('fs');
(async()=>{let b=await chromium.launch({channel:'chrome',headless:true,args:['--enable-unsafe-swiftshader','--use-angle=swiftshader']});
try{
fs.mkdirSync('.build',{recursive:true})
const p=await b.newPage();p.on('pageerror',e=>console.log('Error',e.message,e.stack.slice(0,320)));p.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,220))})
await p.context().setOffline(true);
for(let name of process.argv.slice(3)){
let [route,width,height,theme]=name.split(':');await p.setViewportSize({width:+width||1440,height:+height||1000});
let t=Date.now();await p.goto(pathToFileURL(path.resolve(process.argv[2])).href+'#'+route);await p.evaluate(()=>document.fonts.ready);if(theme==='dark')await p.locator('[data-action=theme]').click();
await p.waitForTimeout(360);console.log(name,Date.now()-t,await p.evaluate(()=>[document.title,document.body.scrollWidth,document.body.scrollHeight]));
await p.screenshot({path:'.build/'+name.replaceAll('/','-').replaceAll(':','-')+'.png'})
}}finally{await b.close()}})().catch(e=>{console.error(e);process.exit(1)})
