#!/bin/bash
# Engram smoke test on one GPU: the unit tests, then short training runs with Qwen3-0.6B
# shapes (no Engram, dense tables, each sparse table optimizer, a save/resume, and a
# Gated DeltaNet hybrid). Run it where Megatron-LM and Transformer Engine are installed,
# e.g. inside NVIDIA's NeMo container; on a Slurm cluster, call it from a one-GPU job.
#
# Usage:
#   MEGATRON_LM=/path/to/Megatron-LM \
#   DATA_PREFIX=/path/to/corpus_text_document \
#   TOKENIZER=Qwen/Qwen3-0.6B-Base \
#   CKPT_DIR=/path/to/engram-smoke \
#   bash examples/smoke_test.sh
#
#   MEGATRON_LM  Megatron-LM checkout (default: the copy inside the NeMo container)
#   DATA_PREFIX  Megatron indexed dataset (the .bin/.idx prefix written by
#                tools/preprocess_data.py), tokenized with TOKENIZER
#   TOKENIZER    Hugging Face tokenizer name or directory
#   CKPT_DIR     output directory (use a new one per run): one log per training run,
#                plus the checkpoint of the save/resume test in $CKPT_DIR/ckpt
#   ONLY         optional space-separated subset of run names, e.g. "engram-sgd gdn-engram"
# Paths must not contain spaces (the argument lists below are split on whitespace).
set -uo pipefail
MEGATRON_LM=${MEGATRON_LM:-/opt/Megatron-Bridge/3rdparty/Megatron-LM}
: "${DATA_PREFIX:?set DATA_PREFIX to a Megatron indexed dataset prefix}"
: "${TOKENIZER:?set TOKENIZER to a Hugging Face tokenizer name or directory}"
: "${CKPT_DIR:?set CKPT_DIR to an output directory}"
OUT=$CKPT_DIR; mkdir -p "$OUT"
ENGRAM=$(cd "$(dirname "$0")/.." && pwd)
export MEGATRON_LM PYTHONPATH=$ENGRAM/src CUDA_DEVICE_MAX_CONNECTIONS=1

echo "===== unit tests ====="
(cd "$ENGRAM" && python -m pytest -q tests 2>&1 | tail -n 3)

QWEN3_0P6B="--num-layers 28 --hidden-size 1024 --ffn-hidden-size 3072 --num-attention-heads 16
  --group-query-attention --num-query-groups 8 --kv-channels 128 --qk-layernorm
  --normalization RMSNorm --norm-epsilon 1e-6 --swiglu --position-embedding-type rope
  --rotary-base 1000000 --disable-bias-linear --seq-length 4096 --max-position-embeddings 4096
  --attention-dropout 0.0 --hidden-dropout 0.0 --init-method-std 0.02
  --transformer-impl transformer_engine --bf16"
# Qwen3.5-style: 3 Gated DeltaNet layers per full-attention layer.
GDN="--experimental-attention-variant gated_delta_net --linear-attention-freq 4"
TRAIN="--micro-batch-size 8 --global-batch-size 64 --lr 3e-4 --min-lr 3e-5
  --lr-decay-style cosine --lr-warmup-iters 5 --weight-decay 0.1 --clip-grad 1.0
  --cross-entropy-loss-fusion --cross-entropy-fusion-impl native --manual-gc --manual-gc-interval 100
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model $TOKENIZER
  --data-path $DATA_PREFIX --split 990,10,0
  --log-interval 5 --log-throughput --eval-iters 0 --eval-interval 100000"
# 2- and 3-grams, 8 heads x 64 dims each, ~977k rows/head -> ~2.0B table params.
ENGRAM_ARGS="--engram-layers 1 14 --engram-table-size 977000"

ONLY=${ONLY:-}

run() {  # name, args...
  local name=$1; shift
  if [ -n "$ONLY" ] && [[ " $ONLY " != *" $name "* ]]; then return; fi
  echo "===== $name ====="
  timeout 1200 torchrun --nproc_per_node=1 --master_port=$((29500 + RANDOM % 500)) \
    "$ENGRAM/scripts/pretrain_gpt_engram.py" "$@" > "$OUT/$name.log" 2>&1
  echo "===== $name exit=$? ====="
}

run dense-baseline   $QWEN3_0P6B $TRAIN --train-iters 30
run engram-megatron  $QWEN3_0P6B $TRAIN $ENGRAM_ARGS --train-iters 30
# Plain SGD at a high LR with table-gradient clipping (see "Matching a Hugging Face
# trainer recipe" in the README).
run engram-sgd       $QWEN3_0P6B $TRAIN $ENGRAM_ARGS --train-iters 30 \
  --engram-table-optimizer sgd --engram-table-lr 0.5 --engram-table-grad-clip 10
run engram-adagrad   $QWEN3_0P6B $TRAIN $ENGRAM_ARGS --train-iters 30 \
  --engram-table-optimizer rowwise_adagrad --engram-table-lr 0.05
# A 70-iteration run interrupted at 60 (--exit-interval), then resumed from its checkpoint;
# checks that the tables and their Adam state survive.
SPARSE_ADAM="--engram-table-optimizer sparse_adam --engram-table-lr 1e-3"
run engram-adam      $QWEN3_0P6B $TRAIN $ENGRAM_ARGS $SPARSE_ADAM --train-iters 70 --exit-interval 60 \
  --save "$OUT/ckpt" --save-interval 50
run engram-adam-resume $QWEN3_0P6B $TRAIN $ENGRAM_ARGS $SPARSE_ADAM --train-iters 70 \
  --load "$OUT/ckpt" --save "$OUT/ckpt" --save-interval 1000
run gdn-baseline     $QWEN3_0P6B $GDN $TRAIN --train-iters 30
run gdn-engram       $QWEN3_0P6B $GDN $TRAIN $ENGRAM_ARGS $SPARSE_ADAM --train-iters 30

for f in "$OUT"/*.log; do
  echo "--- $(basename "$f")"
  grep -E "> Engram at|loaded checkpoint|successfully saved|engram tables|iteration +(10|30|60|61|70)/" "$f" | tail -n 8 | cut -c1-230
  grep -E "Error|error:|Traceback|NotImplemented" "$f" | grep -v triton_kernels | tail -n 4 | cut -c1-300
done
exit 0  # the summary greps above return 1 when they find no errors
