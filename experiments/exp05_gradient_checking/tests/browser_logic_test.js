"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const root=path.resolve(__dirname,"../../..");
const html=fs.readFileSync(path.join(root,"docs/exp05_gradient_checking/index.html"),"utf8");
const source=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const defaults={function:"exponential",precision:"float64",scalarExponent:"-5",model:"3",probe:"0",fault:"correct",auditExponent:"-5"};
const nodes={};
for(const match of html.matchAll(/id="([^"]+)"/g)){const id=match[1];nodes[id]={value:defaults[id]||"",innerHTML:"",textContent:"",events:{},addEventListener(k,f){this.events[k]=f}}}
const ctx=vm.createContext({document:{getElementById:id=>nodes[id]}});
vm.runInContext(source,ctx);
const call=s=>vm.runInContext(s,ctx);
const set=(id,val,event="change")=>{nodes[id].value=String(val);nodes[id].events[event]()};
const csv=name=>{
 const lines=fs.readFileSync(path.join(root,"experiments/exp05_gradient_checking/results",name),"utf8").trim().split(/\r?\n/);
 const keys=lines.shift().split(",");
 return lines.map(line=>Object.fromEntries(line.split(",").map((v,i)=>[keys[i],v])));
};
assert.match(nodes.auditStatus.innerHTML,/PASS/);
assert.equal((nodes.coordinateRows.innerHTML.match(/<tr>/g)||[]).length,17);
set("fault","sign_flip");assert.match(nodes.auditStatus.innerHTML,/FAIL/);
set("fault","scale_mismatch");assert.match(nodes.auditStatus.innerHTML,/FAIL/);
set("fault","zero_component");assert.match(nodes.auditStatus.innerHTML,/FAIL/);
set("probe",1);set("model",0);assert.equal((nodes.coordinateRows.innerHTML.match(/<tr>/g)||[]).length,2);
set("auditExponent",-2,"input");
nodes.auditReset.events.click();assert.match(nodes.auditStatus.innerHTML,/PASS/);
set("precision","float32");set("scalarExponent",-16,"input");assert.equal(nodes.collapsed.textContent,3);
set("function","quadratic");nodes.scalarReset.events.click();assert.equal(nodes.collapsed.textContent,0);
const modelNames=JSON.parse(call("JSON.stringify(modelNames)"));
for(const r of csv("coordinate_checks.csv")){
 const a=call("audit("+modelNames.indexOf(r.model)+","+r.probe+","+JSON.stringify(r.fault)+",AUDIT_H)").rows.find(v=>v.label===r.coordinate);
 assert.ok(Math.abs(a.a-Number(r.analytical))<1e-10,"candidate "+r.model+" "+r.coordinate);
 assert.ok(Math.abs(a.n-Number(r.numerical))<1e-7,"numerical "+r.model);
 assert.equal(a.passed,r.passed==="True");
}
for(const r of csv("directional_checks.csv")){
 const a=call("audit("+modelNames.indexOf(r.model)+","+r.probe+","+JSON.stringify(r.fault)+",AUDIT_H)").dirs.find(v=>v.name===r.direction);
 assert.ok(Math.abs(a.a-Number(r.analytical))<1e-10);
 assert.ok(Math.abs(a.n-Number(r.numerical))<1e-7);
 assert.equal(a.passed,r.passed==="True");
}
const scalar=csv("scalar_sweep.csv");
for(const r of scalar){
 const a=call("scalarSample("+[r.function,r.precision,r.method].map(JSON.stringify).join(",")+","+r.h+")");
 assert.equal(a.valid,r.valid==="True");
 // NumPy exp and Math.exp may round differently; compare exact reference and robust moderate-h estimates.
 assert.ok(Math.abs(a.reference-Number(r.reference))<1e-14);
 if(a.valid&&r.precision==="float64"&&Number(r.h)>=1e-5)assert.ok(Math.abs(a.estimate-Number(r.estimate))<1e-9);
}
const desc=call("descent()");
csv("descent_validation.csv").forEach((r,i)=>{assert.ok(Math.abs(desc[i].actual-Number(r.actual_change))<1e-13);assert.ok(Math.abs(desc[i].predicted-Number(r.predicted_change))<1e-13)});
assert.equal((nodes.referenceRows.innerHTML.match(/<tr>/g)||[]).length,5);
assert.equal((nodes.descentRows.innerHTML.match(/<tr>/g)||[]).length,8);
for(const id of ["scalarChart","ratioChart"])assert.doesNotMatch(nodes[id].innerHTML,/NaN|Infinity/);
assert.match(call("fmt(1.23e-11)"),/1.23 × 10<sup>−11<\/sup>/);
assert.match(nodes.kink.innerHTML,/Derivative undefined/);
assert.match(nodes.blind.innerHTML,/Coordinates fail/);
console.log("Browser logic, 344 coordinate and 120 directional parity checks, scalar validity, descent and textbook notation: PASS");
console.log("Scope: DOM-mock logic test; real browser layout requires manual verification.");
