"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),vm=require("node:vm");
const E="exp07_comparative_research_report";
const root=path.resolve(__dirname,"../../.."),dir=path.join(root,"docs",E);
const html=fs.readFileSync(path.join(dir,"index.html"),"utf8"),elements=new Map();
const document={getElementById(id){
  assert.match(html,new RegExp('id="'+id+'"'));
  if(!elements.has(id))elements.set(id,{value:"",innerHTML:"",textContent:"",listeners:{},addEventListener(name,fn){this.listeners[name]=fn;},setAttribute(name,value){this[name]=value;}});
  return elements.get(id);
}};
const ctx=vm.createContext({module:{exports:{}},document,console});
vm.runInContext(fs.readFileSync(path.join(dir,"dashboard_data.js"),"utf8"),ctx);
const payload=JSON.parse(fs.readFileSync(path.join(__dirname,"..","results","dashboard_data.json"),"utf8"));
assert.deepEqual(JSON.parse(JSON.stringify(ctx.RESEARCH_DATA)),payload);
vm.runInContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],ctx);
const api=ctx.module.exports;
assert.equal(api.checks(),59);
assert.match(api.fmt(2.34e-12),/2.34 × 10<sup>-12<\/sup>/);
assert.equal(api.fmt(103490.63887488328),"1.03491 × 10<sup>5</sup>");
assert.match(html,/Condition numbers — logarithmic scale/);
assert.match(html,/log<sub>10<\/sub>\(κ\)/);
// A missing, non-finite, or numerically incorrect reference must not silently pass.
const spectral=ctx.RESEARCH_DATA.spectral[0],original=spectral.spectral_radius;
for(const bad of [undefined,null,NaN,Infinity,"invalid",original+0.001]){
  spectral.spectral_radius=bad;
  assert.throws(()=>api.checks(),/Reference comparison failed/);
}
spectral.spectral_radius=original;
assert.equal(api.checks(),59);
api.init();
const element=id=>elements.get(id);
const set=(id,value,event="input")=>{element(id).value=String(value);element(id).listeners[event]();};
assert.match(element("status").textContent,/59.*PASS/);
assert.match(element("overview").innerHTML,/27/);
assert.match(element("overview").innerHTML,/450\/450/);
assert.match(element("overview").innerHTML,/83,614/);
assert.match(element("spectralChart").innerHTML,/1\.03491 × 10⁵/);
assert.match(element("spectralRows").innerHTML,/0 \(underflow\)/);
assert.match(element("rankChart").innerHTML,/99\.9901%/);
assert.match(element("rankChart").innerHTML,/99\.6337%/);
// All spectral representations, boundary regimes, and zero-update edge case.
for(let i=0;i<5;i++){
  set("geometry",i,"change");
  assert.match(element("spectralMetrics").innerHTML,/Convergent/);
}
set("rate",0);
assert.match(element("spectralMetrics").innerHTML,/No update/);
set("rate",1);
assert.match(element("spectralMetrics").innerHTML,/Boundary/);
set("rate",1.2);
assert.match(element("spectralMetrics").innerHTML,/Unstable worst-case/);
set("steps",0);
assert.match(element("spectralMetrics").innerHTML,/Worst-case loss ratio<\/small><strong>1<\/strong>/);
// At a minimax rate the whitened spectral bound is below float64 range.
set("rate",0.5);set("steps",120);set("geometry",4,"change");
assert.match(element("spectralMetrics").innerHTML,/0 \(underflow\)/);
// Curvature chart and table should use the same numerical precision.
for(let i=0;i<=10;i++)set("scale",i);
assert.match(element("curvatureChart").innerHTML,/0\.0139628/);
assert.match(element("curvatureMetrics").innerHTML,/1\.92945 × 10<sup>-8<\/sup>/);
set("scale",0);
assert.match(element("curvatureChart").innerHTML,/0\.291667/);
// Both targets and every possible PCA rank.
for(const target of ["low_variance_target","original"]){
  set("target",target,"change");
  for(let i=0;i<=3;i++)set("rank",i);
  assert.match(element("rankMetrics").innerHTML,/Target training R²<\/small><strong>100%<\/strong>/);
}
// Verify every recorded panel, its row count, and header/body column alignment.
const panels={
  gd:[7,[0,2]],logistic:[7,[1,2,3,4,5]],network:[7,[1,2,3,4]],
  audits:[40,[3]],image:[8,[0,1,2,3,4]],pca:[12,[1,2,3]]
};
for(const [key,[count,numeric]] of Object.entries(panels)){
  set("studyFilter",key,"change");
  const table=element("recordedTable").innerHTML;
  const headers=[...table.match(/<thead>([\s\S]*?)<\/thead>/)[1].matchAll(/<th scope="col"( class="num")?>/g)];
  const aligned=xs=>xs.flatMap((m,i)=>m[1]?[i]:[]);
  assert.deepEqual(aligned(headers),numeric,key+" header alignment");
  const rows=[...table.match(/<tbody>([\s\S]*?)<\/tbody>/)[1].matchAll(/<tr>([\s\S]*?)<\/tr>/g)];
  assert.equal(rows.length,count,key+" row count");
  for(const r of rows){
    const cells=[...r[1].matchAll(/<td( class="num")?>/g)];
    assert.equal(cells.length,headers.length,key+" cell count");
    assert.deepEqual(aligned(cells),numeric,key+" cell alignment");
  }
  assert.doesNotMatch(table,/NaN|Infinity|undefined/);
}
set("studyFilter","gd","change");
assert.match(element("recordedTitle").textContent,/Gradient descent/);
assert.match(element("recordedNote").textContent,/not normalized loss ratios/);
assert.match(element("recordedTable").innerHTML,/Final MSE/);
// Reset and check every displayed SVG bar is finite and nonnegative.
element("reset").listeners.click();
assert.equal(element("rank").value,"2");
assert.equal(element("target").value,"low_variance_target");
assert.equal(element("geometry").value,"3");
assert.equal(element("rate").value,"0.5");
assert.equal(element("steps").value,"120");
assert.equal(element("scale").value,"1");
assert.equal(element("studyFilter").value,"gd");
assert.match(element("rankMetrics").innerHTML,/99.9901%/);
for(const id of ["spectralChart","curvatureChart","rankChart"]){
  for(const m of element(id).innerHTML.matchAll(/width="([^"]+)"/g)){
    assert(Number.isFinite(Number(m[1]))&&Number(m[1])>=0,id+" invalid width");
  }
}
for(const el of elements.values())assert.doesNotMatch(el.innerHTML,/NaN|Infinity|undefined/);
console.log("Dashboard snapshot, 59 independent bridge comparisons, controls, reset and textbook notation: PASS");
console.log("Log scale, underflow annotation, scientific notation, all 6 evidence panels, alignment and invalid-reference checks: PASS");
console.log("Scope: DOM-mock logic test; actual browser visual layout requires manual verification.");
