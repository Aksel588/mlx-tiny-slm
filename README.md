# Tiny SLM with MLX

A character-level Small Language Model trained with Apple's **[MLX](https://ml-explore.github.io/mlx/)** framework on Apple Silicon (M-series Macs).

Everything lives in one notebook: corpus, model, training, and generation — including the Shakespeare + silicon-sonnet twist.

## Requirements

- macOS on Apple Silicon (M1 / M2 / M3 / M4 …)
- Python 3.10+
- [MLX](https://github.com/ml-explore/mlx)
- Jupyter (`jupyter` / VS Code / Cursor notebook)

```bash
pip install mlx
# optional plot in the notebook:
pip install matplotlib
```

## Run

Open [`tiny_slm_mlx.ipynb`](tiny_slm_mlx.ipynb) and run all cells top to bottom:

1. Imports  
2. Corpus & hyperparameters  
3. Tokenizer + model  
4. Train (saves `model_weights.safetensors`)  
5. Optional loss curve  
6. Generate / showcase / your own prompt  
7. Reload weights later without retraining  

Or from a terminal:

```bash
jupyter notebook tiny_slm_mlx.ipynb
```

## What's inside the notebook

| Section | What it does |
|---------|----------------|
| Corpus | Hamlet + *As You Like It* + MLX silicon sonnet (shared vocab source) |
| Model | Embedding → sinusoidal PE → causal `TransformerEncoder` → linear head |
| Train | Adam + `mx.compile`, next-character cross-entropy, 15 epochs |
| Generate | Temperature sampling via `mx.random.categorical` (logits, not probs) |
| Showcase | Fun seeds like `"Oh tiny "` and `"with MLX "` |

## Notes

- Weights are gitignored (`*.safetensors`); re-run the Train cell after cloning.
- Changing the corpus cells invalidates old weights — train again.
- Educational toy, not a production LLM.
