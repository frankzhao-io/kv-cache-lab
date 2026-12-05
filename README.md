# kv-cache-lab

Zero-dependency interactive **LLM KV-Cache, GQA Memory & RoPE Inference Visualizer** in pure JS (`Float64Array`).

## Features

- **Real Causal Attention Equivalence (`js/engine.js`)**: Executes actual `Float64Array` causal attention with and without KV-Cache, proving numerical equivalence (`err < 1e-10`) while cutting per-step decode compute from $O(N^2)$ to $O(N)$.
- **GQA & KV Quantization Modeling**: Compare `MHA (32/32)` vs `GQA (32/8)` vs `MQA (32/1)` and `FP16` vs `INT8/FP8` KV-Cache memory footprints.
- **RoPE 2D Rotation Dial**: Visualizes Rotary Position Embeddings rotating `q` and `k` vectors by $m\theta$ and demonstrates relative-position dot-product invariance.

## Usage

Open `index.html` in any modern browser, or run the Node.js verification suite:

```bash
node scripts/test.js
```
