"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const root=path.resolve(__dirname,"../../..");
const html=fs.readFileSync(path.join(root,"docs/exp04_neural_network_backpropagation/index.html"),"utf8");
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const nodes={},defaults={dataset:"xor",activation:"tanh",init:"fixed",eta:"1"};
for(const match of html.matchAll(/id="([^"]+)"/g)){const id=match[1];nodes[id]={value:defaults[id]||"",innerHTML:"",textContent:"",events:{},addEventListener(k,f){this.events[k]=f}}}
let tick=null;
const ctx=vm.createContext({document:{getElementById:id=>nodes[id]},setInterval:f=>{tick=f;return 1},clearInterval:()=>{tick=null}});
vm.runInContext(code,ctx);
const call=source=>vm.runInContext(source,ctx);
const click=id=>nodes[id].events.click();
assert.equal(nodes.epoch.textContent,0);
click("step");assert.equal(nodes.epoch.textContent,1);
assert.ok(Math.abs(call("history[1].loss")-.6814330014878384)<1e-12);
click("ten");assert.equal(nodes.epoch.textContent,11);
click("play");assert.ok(tick);tick();assert.equal(nodes.epoch.textContent,15);click("play");assert.equal(tick,null);
click("run");assert.equal(nodes.epoch.textContent,500);assert.equal(nodes.accuracy.textContent,"100%");
click("reset");assert.equal(nodes.epoch.textContent,0);
for(const [id,value] of [["init","zero"],["activation","identity"],["dataset","linear"]]){nodes[id].value=value;nodes[id].events.change();assert.equal(nodes.epoch.textContent,0)}
nodes.dataset.value="xor";nodes.activation.value="tanh";nodes.init.value="zero";nodes.init.events.change();click("ten");assert.equal(call("history[10].hidden"),0);assert.equal(call("history[10].output"),0);
nodes.eta.value="0";nodes.eta.events.change();assert.match(nodes.status.textContent,/Enter a learning rate/);
nodes.eta.value="1";nodes.eta.events.change();
const csv=fs.readFileSync(path.join(root,"experiments/exp04_neural_network_backpropagation/results/summary.csv"),"utf8").trim().split(/\r?\n/).slice(1).map(v=>v.split(","));
for(let i=0;i<csv.length;i++){let r=call("simulate(...runs["+i+"].slice(1))");assert.ok(Math.abs(r.s.loss-Number(csv[i][7]))<1e-10);assert.equal(r.s.accuracy,Number(csv[i][8]));assert.equal(r.first,csv[i][9]===""?null:Number(csv[i][9]));assert.ok(Math.abs(r.initial.derivative-Number(csv[i][11]))<1e-12)}
assert.equal((nodes.comparison.innerHTML.match(/<tr>/g)||[]).length,7);
assert.equal((nodes.params.innerHTML.match(/<tr>/g)||[]).length,17);
assert.equal((nodes.predictions.innerHTML.match(/<tr>/g)||[]).length,4);
for(const id of ["architecture","surface","lossChart","gradChart"])assert.doesNotMatch(nodes[id].innerHTML,/NaN|Infinity/);
assert.match(call("fmt(1.23e-11)"),/1.23 × 10<sup>−11<\/sup>/);
console.log("Browser logic, 7-run Python parity, first update, controls, chart coordinates and textbook notation: PASS");
console.log("Scope: DOM-mock logic test only; actual browser rendering requires browser verification.");
