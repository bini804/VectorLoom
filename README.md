# VectorLoom

**Natural language processing** · Train a small Word2Vec model and see how shared context changes word similarity.

![Training loss curve and nearest neighbors for cat, with dog ranked first](./preview.png)

**[Download app ZIP](https://github.com/bini804/VectorLoom/archive/refs/heads/main.zip)** · [Full-size preview](./preview.png) · [Tests](./test.cjs)

Extract the ZIP and open `index.html` in a browser. The app runs offline.

> **Try it** — Select **cat** and compare its closest word, **dog**, with the words the model expects nearby.

## Run

Open index.html in a modern browser. No packages or network required. Run `node --test test.cjs` with Node 20+ for the model tests.

## Experiment

1. Train the built-in example at radius 2 for 30 epochs. Select cat. Its nearest input vector is dog, with cosine similarity about 0.917. The words share many contexts.
2. Compare that ranking with the predicted context list. The second list estimates words likely to occur around cat, using the output weights.
3. Change the radius to 1, retrain and inspect how the pair count changes. Try your own text with one sentence per line.
4. Export the model to JSON. The vocabulary indexes both weight matrices. Pairs contain center and target indexes. Exported pair information can reveal parts of the original text.

## Implementation

engine.js lowercases and normalizes Unicode, tokenizes each line and generates both directions of each context pair. Training uses 12-dimensional embeddings, a seeded shuffle, decaying stochastic gradient descent and a full softmax. The loss chart shows mean negative log likelihood during each epoch in natural log units. Input and output rows are updated from the same pre-update state.

For P pairs, vocabulary V, dimension D and E epochs, work is O(E × P × V × D). Memory is O(V × D + P + E). Limits of 500 tokens, 80 unique words and 60 epochs keep training small. Training runs synchronously and may briefly pause the interface on slower devices. Single-word lines produce no training pairs. Scores on a tiny corpus are illustrative and do not measure general semantic accuracy.

app.js handles model inspection, the SVG chart and JSON export. style.css controls layout. test.cjs checks window boundaries, Unicode, stable softmax, learning, limits and reproducibility.
