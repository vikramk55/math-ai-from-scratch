/*
 * Optional dependency-free JS logic smoke test (Node.js 18+).
 * Run from repository root: node experiments/exp01_gradient_descent/tests/browser_logic_test.js
 * Uses a lightweight DOM mock. This is not a real browser/layout test.
 */
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../../../docs/exp01_gradient_descent/index.html"), "utf8");
const scripts = [...source.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length, 1, "One self-contained script");

function mockElement(value = "") {
  const handlers = {};
  return {
    value, textContent: "", innerHTML: "", className: "", disabled: false,
    attributes: {}, style: {}, dataset: {},
    classes: new Set(),
    classList: {toggle() {}},
    addEventListener(event, callback) {handlers[event] = callback;},
    setAttribute(name, val) {this.attributes[name] = val;},
    trigger(event) {if (!this.disabled) {assert.ok(handlers[event], event);handlers[event]();}},
  };
}
const elements = new Map();
for (const match of source.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)) {
  const [tag, id] = match;
  assert.ok(!elements.has(id), "Unique ID: " + id);
  const initial = /\bvalue="([^"]*)"/.exec(tag);
  elements.set(id, mockElement(initial ? initial[1] : ""));
}
const presets = [...source.matchAll(/<button[^>]*class="btn preset"[^>]*data-rate="([^"]+)"[^>]*>/g)].map(m => {
  const e = mockElement();
  e.dataset.rate = m[1];
  return e;
});
assert.equal(presets.length, 4);
const get = id => {assert.ok(elements.has(id),"DOM target exists: "+id);return elements.get(id);};
let timer = null;
const context = {
  document: {getElementById: get, querySelectorAll: selector => {
    assert.equal(selector, ".preset");return presets;
  }},
  setInterval: callback => {assert.equal(timer,null);timer=callback;return 1;},
  clearInterval: () => {timer=null;},
};
vm.runInNewContext(scripts[0][1],context,{filename:"docs/exp01_gradient_descent/index.html"});
const click = id => get(id).trigger("click");
const text = id => get(id).textContent;
const input = (id,value) => {get(id).value=String(value);get(id).trigger("input");};
const preset = rate => presets.find(p=>Number(p.dataset.rate)===rate).trigger("click");

// Manual state and direct input events.
assert.equal(text("manualLoss"),"22");
input("manualW",3);input("manualB",2);
assert.equal(text("manualLoss"),"0");
assert.equal(text("manualDw"),"0");
assert.equal(text("manualDb"),"0");
click("manualReset");assert.equal(text("manualLoss"),"22");
click("manualOptimum");assert.equal(text("manualLoss"),"0");
assert.equal((get("residualRows").innerHTML.match(/<tr>/g)||[]).length,5);

// Illustrative scalar quadratic has different stability behavior.
click("tangentHalf");assert.equal(text("nextLoss"),"0");
click("tangentLarge");assert.equal(text("nextLoss"),"36");
click("tangentReset");assert.equal(text("nextLoss"),"2.56");
input("tangentW",3);assert.equal(text("slope"),"0");

// First update, +10, play/pause and reset.
click("trainStep");
assert.equal(text("trainW"),"1.2");
assert.equal(text("trainB"),"0.4");
assert.equal(text("trainLoss"),"9.04");
click("trainTen");assert.equal(text("epochLabel"),"Epoch 11 of 60");
click("trainPlay");assert.equal(text("trainPlay"),"Pause");timer();
assert.equal(text("epochLabel"),"Epoch 12 of 60");
click("trainPlay");assert.equal(timer,null);assert.equal(text("trainPlay"),"Play");
click("trainReset");assert.equal(text("epochLabel"),"Epoch 0 of 60");

// Boundary oscillation and divergent trajectory.
preset(0.5);click("trainStep");assert.equal(text("trainW"),"6");
click("trainStep");assert.equal(text("trainW"),"0");assert.equal(text("trainLoss"),"18");
preset(0.6);
for(let i=0;i<6;i++) click("trainTen");
assert.equal(text("epochLabel"),"Epoch 60 of 60");
assert.equal(text("trainLoss"), "6.175 × 10¹⁸");
assert.ok(vm.runInNewContext("history.at(-1).loss", context) > 1e18);
assert.equal(get("trainStep").disabled,true);
assert.equal(get("trainPlay").disabled,true);
input("trainEta",0.1);
assert.equal(text("epochLabel"),"Epoch 0 of 60");
assert.equal(get("trainStep").disabled,false);
for(let i=0;i<6;i++) click("trainTen");
assert.equal(text("trainLoss"), "9.394 × 10⁻¹²");
assert.ok(vm.runInNewContext("history.at(-1).loss", context) < 1e-10);

// All generated SVGs and comparison records exist, with no nonfinite coordinates.
for(const id of ["manualChart","tangentChart","trainingChart","historyChart","comparisonChart","stabilityChart"]){
  assert.equal(get(id).attributes.viewBox,"0 0 660 340");
  assert.ok(get(id).innerHTML.includes("<polyline"),id);
  assert.ok(!/NaN|Infinity/.test(get(id).innerHTML),id+" finite coordinates");
}
assert.equal((get("comparisonRows").innerHTML.match(/<tr>/g)||[]).length,7);
// The rendered table must preserve precision in textbook scientific notation.
const comparison = get("comparisonRows").innerHTML;
for (const expected of ["4.88372 × 10⁻¹", "9.39417 × 10⁻¹²", "7.88861 × 10⁻³²",
                        "1.34221 × 10⁻¹", "1.80000 × 10¹", "1.99193 × 10³", "6.17500 × 10¹⁸", "−1.757 × 10⁹"]) {
  assert.ok(comparison.includes(expected), "Expected textbook notation: " + expected);
}
assert.ok(!/\d[eE][+\-]\d+/.test(comparison), "No raw exponential notation in comparison table");
assert.equal(vm.runInNewContext("scientific(0, 5)", context), "0");
assert.equal(vm.runInNewContext("scientific(-1.234e-12, 3)", context), "−1.234 × 10⁻¹²");
assert.equal(vm.runInNewContext("fmt(9.04, 6)", context), "9.04");
assert.ok(!/<script[^>]+src=|<link[^>]+href=/.test(source),"No external CSS/JS dependencies");
console.log("PASS: manual controls, scalar steps, training updates, playback handlers, reset, boundary/divergence, seven comparison rows, and finite SVG chart coordinates.");
console.log("Scope: DOM-mock logic test only; actual browser rendering still requires local verification.");
