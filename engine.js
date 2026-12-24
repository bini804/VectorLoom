'use strict';
// Each line is a separate sequence. A context window never crosses a line.
function prepare(text, radius) {
  if (![1,2,3].includes(radius)) throw Error('Choose a radius from 1 to 3.');
  const ids = new Map(), pairs = [];
  let size = 0;
  for (const line of text.split(/\r?\n/)) {
    const words = line.toLowerCase().normalize('NFKC').match(/[\p{L}\p{M}\p{N}]+/gu) || [];
    size += words.length;
    if (size > 500) throw Error('Reduce your corpus to 500 tokens.');
    const seq = words.map(word => {
      if (!ids.has(word)) ids.set(word, ids.size);
      return ids.get(word);
    });
    seq.forEach((center,i) => {
      for (let j=Math.max(0,i-radius); j<=Math.min(seq.length-1,i+radius); j++)
        if (i !== j) pairs.push([center,seq[j]]);
    });
  }
  if (ids.size < 2 || ids.size > 80 || !pairs.length)
    throw Error('Use 2–80 distinct words and at least one line with two words.');
  return {vocab:Array.from(ids.keys()),pairs,size};
}

function distribution(input,output) {
  const logits = output.map(row => {
    let sum = 0;
    for (let i=0;i<row.length;i++) sum += input[i]*row[i];
    return sum;
  });
  const peak = Math.max(...logits);
  const weights = logits.map(x => Math.exp(x-peak));
  const total = weights.reduce((a,b) => a+b,0);
  return weights.map(w => w/total);
}

function train(text,radius=2,epochs=30) {
  if (!Number.isInteger(epochs) || epochs<1 || epochs>60) throw Error('Use 1–60 epochs.');
  const corpus = prepare(text,radius);
  const pairs = corpus.pairs.slice();
  const dims = 12;
  let seed = 20261224;
  const random = () => ((seed = (Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  const matrix = () => corpus.vocab.map(() => Array.from({length:dims},() => (random()-.5)*.3));
  const vectors = matrix(), output = matrix(), loss = [];
  for (let epoch=0;epoch<epochs;epoch++) {
    for (let j=pairs.length-1;j>0;j--) {
      const k = Math.floor(random()*(j+1));
      [pairs[k],pairs[j]] = [pairs[j],pairs[k]];
    }
    const rate = .18*(1-.8*epoch/epochs);
    let total = 0;
    for (const [center,target] of pairs) {
      const input = vectors[center];
      const probs = distribution(input,output);
      total -= Math.log(Math.max(1e-15,probs[target]));
      const step = Array(dims).fill(0);
      // Accumulate the input gradient using each output row before updating it.
      for (let j=0;j<output.length;j++) {
        const delta = rate*((j===target?1:0)-probs[j]);
        for (let d=0;d<dims;d++) {
          step[d] += delta*output[j][d];
          output[j][d] += delta*input[d];
        }
      }
      for (let d=0;d<dims;d++) input[d] += step[d];
    }
    loss.push(total/pairs.length);
  }
  return {...corpus,vectors,output,loss,radius,epochs};
}

function inspect(model,id) {
  const {vocab,vectors,output,pairs} = model;
  const v = vectors[id], counts = Array(vocab.length).fill(0);
  for (const [center,target] of pairs) if (center===id) counts[target]++;
  const probs = distribution(v,output);
  return vocab.map((word,i) => ({
    word, count:counts[i], probability:probs[i],
    similarity:v.reduce((sum,x,d) => sum+x*vectors[i][d],0) /
      (Math.hypot(...v)*Math.hypot(...vectors[i]) || 1)
  }));
}
if (typeof module !== 'undefined') module.exports = {prepare,train,distribution,inspect};
