"use strict";
const fs=require("node:fs"),path=require("node:path"),vm=require("node:vm"),assert=require("node:assert/strict");
const root=path.resolve(__dirname,"../../.."),exp="exp06_svd_and_dimensionality_reduction";
const html=fs.readFileSync(path.join(root,"docs",exp,"index.html"),"utf8");
const elements=new Map();
const fakeCanvas={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData:img=>assert.equal(img.data.length,32*40*4)};
const document={getElementById(id){
  assert.match(html,new RegExp('id="'+id+'"'));
  if(!elements.has(id))elements.set(id,{value:"",innerHTML:"",textContent:"",listeners:{},addEventListener(name,fn){this.listeners[name]=fn;},getContext:()=>fakeCanvas});
  return elements.get(id);
}};
const context={module:{exports:{}},document,console};
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],context);
const api=context.module.exports;
const near=(a,b,tol=2e-7)=>assert.ok(Math.abs(a-b)<=tol,`${a} differs from ${b}`);
function csv(name){
  const lines=fs.readFileSync(path.join(__dirname,"..","results",name+".csv"),"utf8").trim().split(/\r?\n/);
  const keys=lines.shift().split(",");
  return lines.map(l=>Object.fromEntries(l.split(",").map((v,i)=>[keys[i],v])));
}
assert.equal(api.browserChecks(),53);
for(const r of csv("matrix_rank_sweep")){
  const m=api.metrics(r.case==="image"?api.im:api.matrices[r.case],Number(r.rank));
  near(m.error,Number(r.frobenius_error));near(m.tail,Number(r.theoretical_error));
  near(m.energy,Number(r.retained_energy));near(m.rmse,Number(r.rmse));
  assert.equal(m.storage,Number(r.factor_values));
}
for(const r of csv("pca_summary")){
  const m=api.pcaMetrics(api.pcas[r.case],Number(r.rank));
  near(m.energy,Number(r.explained_ratio));near(m.error,Number(r.transformed_error));
  near(m.tail,Number(r.theoretical_error));near(m.rmse,Number(r.original_rmse));
}
assert.match(api.fmt(1.234e-12),/1.234 × 10<sup>-12<\/sup>/);
api.init();
assert.match(elements.get("verificationStatus").textContent,/PASS/);
for(const [id,value,event] of [["matrixCase","repeated","change"],["matrixRank","3","input"],["pcaCase","scaled_standardized","change"],["pcaRank","0","input"],["imageRank","32","input"]]){
  const el=elements.get(id);el.value=value;el.listeners[event]();
}
assert.equal(elements.get("imageRankLabel").textContent,32);
assert.match(elements.get("imageMetrics").innerHTML,/2336/);
assert.equal(elements.get("pcaRankLabel").textContent,0);
elements.get("reset").listeners.click();
assert.equal(elements.get("imageRankLabel").textContent,4);
for(const el of elements.values())assert.doesNotMatch(el.innerHTML,/NaN|Infinity/);
console.log("Browser logic, Python CSV parity (32 rank rows), controls, canvas, and textbook notation: PASS");
console.log("Scope: DOM/canvas mock; verify actual browser layout locally.");
