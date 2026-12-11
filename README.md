# Mini Transformer Translator

A modular English-to-Spanish translator built from scratch with Python and PyTorch.
The project implements the encoder-decoder Transformer architecture without using
PyTorch's built-in Transformer, encoder, decoder, or multi-head attention modules.
See [PROJECT_FILE_GUIDE.md](PROJECT_FILE_GUIDE.md) for a file-by-file inventory.

## Project Objective

Build and train a small Transformer that translates English sentences into Spanish.
This repository follows an incremental implementation plan so that architecture,
training, evaluation, and inference components can be developed and tested
independently.

## Initial Configuration

The initial model and runtime settings are defined in
[`configs/config.yaml`](configs/config.yaml):

- 2 encoder layers and 2 decoder layers
- 128-dimensional model embeddings
- 4 attention heads
- 512-dimensional feed-forward hidden layer
- 0.1 dropout
- Batch size of 32
- Learning rate of `0.0003`
- Maximum sequence length of 64 tokens
- 8000-token vocabulary for each language tokenizer
- Random seed of 42
- Train/validation/test split ratios of 80%/10%/10%
- Automatic CPU or CUDA device selection

## Project Structure

```text
configs/            YAML configuration files
data/raw/           Downloaded, unprocessed datasets
data/processed/     Cleaned train, validation, and test splits
notebooks/          Exploratory analysis and experiments
checkpoints/        Saved model checkpoints
logs/               Training and experiment logs
src/data/           Dataset loading and preprocessing
src/tokenizer/      BPE tokenizer training and management
src/models/         Transformer model components
src/training/       Data loaders, loss functions, and training loops
src/evaluation/     Metrics and test-set evaluation
src/inference/      Translation and autoregressive decoding
tests/              Unit and integration tests
scripts/            Training, evaluation, plotting, and experiment utilities
requirements.txt    Python dependencies
```

The directories under `src/` are Python packages and contain `__init__.py` files.

## Installation

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Preparation

Prepare the English-Spanish OPUS Books dataset and create reproducible local splits:

```bash
python -m src.data.dataset_loader
```

The pipeline validates and deduplicates sentence pairs, creates an 80/10/10
train/validation/test split with seed 42, and saves JSONL files in
`data/processed/`.

## Tokenizer Training

Train separate English and Spanish BPE tokenizers using only the training split:

```bash
python -m src.tokenizer.train_tokenizer
```

The resulting tokenizer JSON files are saved in `models/tokenizers/en/` and
`models/tokenizers/es/`.

### Tokenizer Design

Byte-Pair Encoding (BPE) starts with character-level pieces and repeatedly merges
the most frequent adjacent pieces in the training text. This produces a vocabulary
of subwords that is smaller than a whole-word vocabulary while still handling
rare and unknown words better than character-only tokenization.

The configured 8000-entry vocabulary limits each language's subword inventory.
Both tokenizers define `[PAD]` for batching, `[UNK]` for unseen pieces,
`[BOS]` to mark the start of a sequence, and `[EOS]` to mark its end.

English and Spanish use separate tokenizers because they have different spelling,
frequencies, and subword vocabularies. They are trained only from
`data/processed/train.jsonl`, never from validation or test sentences.

## Embeddings and Positional Encoding

Token IDs are mapped to learned `d_model`-dimensional vectors using `nn.Embedding`,
then scaled by `sqrt(d_model)` as in the original Transformer. Sinusoidal positional
encoding adds a deterministic position-dependent pattern with sine values for even
dimensions and cosine values for odd dimensions. This is necessary because the
attention mechanism processes sequences in parallel and otherwise has no notion
of token order. Dropout is applied after the token and positional embeddings are
combined.

## Multi-Head Attention

Multi-head attention applies learned query, key, and value projections, splits
the projected `d_model` features into parallel heads, runs scaled dot-product
attention for each head, concatenates their outputs, and applies a final learned
output projection. Multiple heads can learn different relationships between
tokens at the same time. `d_model` must be divisible by `num_heads` so every head
receives the same integer-sized feature dimension (`d_k = d_model / num_heads`).
For the initial configuration, four heads each use 32 features.

## Encoder

The encoder first maps source token IDs to scaled embeddings and adds positional
information. Each encoder layer then lets every source position attend to the
other non-padding source positions, adds that result back through a residual
connection and LayerNorm, and applies a position-wise `Linear → ReLU → Linear`
feed-forward block with a second residual connection and LayerNorm. The resulting
contextual representations are passed to subsequent encoder layers and will later
serve as keys and values for decoder cross-attention. Attention maps can be
returned per layer for inspection.

## Decoder

The decoder first embeds the shifted-right Spanish target tokens. Its masked
self-attention lets each target position use only itself and earlier target
positions, preserving autoregressive generation. Cross-attention then uses
decoder states as queries and encoder states as keys and values, allowing the
target sequence to focus on the English source. Target and source padding keys
are excluded by their respective masks. Each attention and feed-forward sublayer
uses dropout, a residual connection, and LayerNorm; self- and cross-attention
maps can be returned per layer.

## Complete Transformer

The top-level model encodes English source IDs, then decodes Spanish target IDs
shifted right while attending to the encoder representations. A final linear
projection maps each decoder state to logits over the Spanish vocabulary; source
and target embedding tables remain independent. The forward pass accepts source
padding and target allowed-position masks, enforces autoregressive causality and
configured target padding, and can return encoder, decoder self-attention, and
decoder cross-attention maps for analysis.

## Training

Run the training and validation loop with:

```bash
python -m src.training.train
```

The loader uses the processed train and validation files and the saved language
tokenizers. Each Spanish sequence is shifted for teacher forcing: the decoder
receives `[BOS, Yo, amo, aprender]` and the labels are `[Yo, amo, aprender, EOS]`.
Cross-entropy is calculated over Spanish-vocabulary logits and ignores Spanish
PAD labels. Backpropagation updates the model through the prediction error, while
gradient clipping limits the total gradient norm to stabilize updates. Adam,
batch size, learning rate, epoch count, and clip norm are configured in
`configs/config.yaml`. The pipeline automatically selects CUDA when available
and otherwise uses CPU, displays batch progress with tqdm, writes `latest.pt`
and the best-validation-loss `best.pt` checkpoints, and records loss history in
`checkpoints/history.json`.

## Evaluation and Translation

After training, evaluate the best checkpoint on the held-out test split:

```bash
python -m src.evaluation.evaluate
```

Translate an English sentence from Python using greedy autoregressive decoding:

```python
from src.inference.translate import translate

spanish = translate("I love machine learning.")
print(spanish)
```

Inference starts with Spanish `[BOS]`, repeatedly selects the highest-logit next
token, and stops at `[EOS]` or the configured maximum sequence length. Evaluation
reports corpus-level SacreBLEU and prints representative source, reference, and
predicted sentences. A best checkpoint must exist before either operation can run.

## Loss Plot, Experiments, and Attention Visualization

Plot recorded training and validation loss:

```bash
python -m scripts.plot_training
```

The plot is written to `logs/training_loss.png` by default. Launch an experiment
with selected model/training hyperparameter overrides and an isolated checkpoint
directory:

```bash
python -m scripts.run_experiment --d-model 256 --num-heads 8 --d-ff 1024 \
  --encoder-layers 3 --decoder-layers 3 --dropout 0.1 \
  --batch-size 16 --learning-rate 0.0002 --epochs 20 \
  --checkpoint-dir checkpoints/experiment-01
```

Visualize decoder cross-attention for a source/target sentence pair:

```bash
python -m scripts.visualize_attention \
  --source "I love machine learning." \
  --target "Me encanta el aprendizaje automático." \
  --output logs/attention.png
```

## Dataset and Limitations

The project loads `Helsinki-NLP/opus_books` with the `en-es` configuration. The
Hub dataset exposes one raw `train` split; this project cleans and deduplicates
it, then creates seeded 80/10/10 train, validation, and test files locally. The
current prepared copy has 92,792 unique non-empty pairs (74,233 train, 9,279
validation, 9,280 test); counts can vary if the upstream dataset changes. Word
length statistics are reported during preparation; the model separately limits
input sequences to 64 BPE tokens.

This is a small educational Transformer, not a production translation system.
Its quality depends on training time and the limited OPUS Books domain, and it
may produce weak or repetitive translations. Greedy decoding is less diverse
than beam search or sampling. The default 8,000-token language vocabularies and
short maximum sequence length can also limit coverage. Training from scratch can
be slow on CPU. No pretrained translation model or external translation API is
used; all model layers and attention are implemented from PyTorch primitives.

## Tests and End-to-End Workflow

Run all tests with:

```bash
python -m pytest -q
```

Run the workflow in order:

```bash
python -m src.data.dataset_loader
python -m src.tokenizer.train_tokenizer
python -m src.training.train
python -m src.evaluation.evaluate
```

Then use `translate(...)` from Python or run the plotting and visualization
commands above. Downloading OPUS Books requires network access; training and
inference use the generated local data, tokenizer files, and checkpoint.
