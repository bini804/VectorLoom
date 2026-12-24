'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const {prepare,train,distribution,inspect} = require('./engine.js');
const sample = 'small cat sleeps\nsmall dog sleeps\nbig cat jumps\nbig dog jumps';
const model = train(sample,1,40);
test('windows stop at line boundaries', () => {
  assert.deepEqual(prepare('x y\na b',2).pairs,[[0,1],[1,0],[2,3],[3,2]]);
});
test('radius and Unicode case normalization', () => {
  assert.equal(prepare('A a ب',2).pairs.length,6);
  assert.deepEqual(prepare('A a ب',1).vocab,['a','ب']);
});
test('softmax stays normalized with large scores', () => {
  assert.deepEqual(distribution([1000],[[2],[2]]),[.5,.5]);
});
test('fixed seed reproduces training', () => assert.deepEqual(train(sample,1,40),model));
test('learns repeated local patterns', () => {
  assert.ok(model.loss[39]<model.loss[0]);
  const rows = inspect(model,1);
  assert.ok(Math.abs(rows[1].similarity-1)<1e-10);
  assert.equal(rows[0].count,1);
  assert.ok(rows[0].probability>rows[1].probability);
});
test('invalid training sets and limits', () => {
  for (const s of ['a','a\nb','x y '.repeat(300)]) assert.throws(()=>train(s));
  assert.throws(()=>train(sample,1,61));
});
