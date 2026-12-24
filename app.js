'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

function metrics(values) {
  $('metrics').innerHTML = Object.entries(values).map(([key,value]) =>
    '<div><small>'+esc(key)+'</small><strong>'+esc(value)+'</strong></div>').join('');
}

function download(name,data) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download = name+'.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

const sample = `the cat drinks milk
the dog drinks water
a cat likes food
a dog likes food
the cat sleeps here
the dog sleeps here
my cat plays outside
my dog plays outside
birds fly above trees
planes fly above clouds
birds travel across skies
planes travel across skies
the student reads books
the teacher reads books
my student studies language
my teacher studies language`;
let model;
function explore() {
  const id = Number($('word').value);
  const items = inspect(model,id);
  const neighbors = items.filter((_,i) => i!==id && model.pairs.some(p => p[0]===i))
    .sort((a,b) => b.similarity-a.similarity).slice(0,5);
  const likely = items.slice().sort((a,b) => b.probability-a.probability).slice(0,5);
  $('neighbors').innerHTML = '<h2>Nearest words · cosine similarity</h2>' +
    neighbors.map(r => '<div class="row"><b>'+esc(r.word)+'</b><small>'+r.similarity.toFixed(3)+
      '</small></div><div class="track"><i style="width:'+50*(1+r.similarity)+'%"></i></div>').join('') +
    '<small>Scale from −1 to +1. Similar words share contexts.</small><article><h2>Predicted context</h2>'+
    likely.map(r => '<div class="row"><span>'+esc(r.word)+'</span><b>'+(100*r.probability).toFixed(1)+'%</b></div>').join('')+
    '<p>These probabilities estimate which words appear nearby.</p></article>';
  $('vector').innerHTML = '<pre>'+model.vectors[id].map(v => v.toFixed(5)).join('\n')+'</pre>'+
    items.filter(r => r.count).map(r => '<span class="tag">'+esc(r.word)+' × '+r.count+'</span> ').join('');
}
function fit() {
  $('notice').textContent = '';
  try {
    model = train($('corpus').value,+$('radius').value,+$('epochs').value);
    const {vocab,loss,pairs} = model;
    const last = loss[loss.length-1];
    metrics({'Words':vocab.length,'Pairs':pairs.length,'Final loss':last.toFixed(3)});
    const low = Math.min(...loss), high = Math.max(...loss);
    const points = loss.map((v,i) => (64+520*i/(loss.length-1))+','+(136-111*(v-low)/(high-low||1))).join(' ');
    $('curve').innerHTML = '<svg viewBox="0 0 600 160" role="img" aria-label="Cross entropy by epoch" style="background:#f3effd">'+
      '<path d="M64 25H584 M64 80H584 M64 136H584" stroke="#dad1ef"/>'+
      '<text x="9" y="30">'+high.toFixed(2)+'</text><text x="9" y="141">'+low.toFixed(2)+'</text>'+
      '<polyline points="'+points+'" stroke="#6340bd" stroke-width="3" fill="none"/></svg>';
    $('last').textContent = 'Epoch '+loss.length;
    $('word').innerHTML = vocab.map((w,i) => pairs.some(p=>p[0]===i) ?
      '<option value="'+i+'">'+esc(w)+'</option>' : '').join('');
    if (vocab.includes('cat') && pairs.some(p=>p[0]===vocab.indexOf('cat'))) $('word').value = vocab.indexOf('cat');
    $('save').disabled = false;
    explore();
  } catch (e) {
    $('notice').textContent = e.message+' Results still show the last successful run.';
    $('save').disabled = true;
  }
}
for (const id of ['corpus','radius','epochs']) $(id).oninput = () => {
  $('notice').textContent = 'Train again to apply changes.';
  $('save').disabled = true;
};
$('fit').onclick = fit;
$('word').onchange = explore;
$('save').onclick = () => download('VectorLoom',model);
$('reset').onclick = () => {
  $('corpus').value = sample;
  $('radius').value = '2';
  $('epochs').value = '30';
  fit();
};
$('reset').click();
