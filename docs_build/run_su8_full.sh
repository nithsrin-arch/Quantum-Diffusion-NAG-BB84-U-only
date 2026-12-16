#!/usr/bin/env bash
# Full-scale SU(8) run: data -> GNN -> diffusion -> guided sampling -> summary.
set -e
cd /home/user/user_work/Quantum-Diffusion-NAG-BB84-U-only
export PYTHONPATH=.
DATA=bb84_data_su8
GNN=runs/su8_full/gnn
DIFF=runs/su8_full/diff
mkdir -p runs/su8_full

echo "=== [1/4] generate SU(8) dataset $(date +%T) ==="
python3 generate_bb84_dataset.py --out-dir $DATA --samples 30000 --probes 2 \
    --parameter-scale-min 0.0 --parameter-scale-max 2.0 \
    --channel-types none,depolarizing,bit_flip,phase_flip,amplitude_damping \
    --max-channel-noise 0.08 --seed 7

echo "=== [2/4] train GNN predictor $(date +%T) ==="
python3 train_bb84_gnn.py --data-dir $DATA --out-dir $GNN \
    --hidden-dim 128 --layers 4 --epochs 60 --batch-size 256 \
    --learning-rate 0.0003 --patience 12

echo "=== [3/4] train U-only diffusion $(date +%T) ==="
python3 train_bb84_diffusion.py --data-dir $DATA --out-dir $DIFF \
    --timesteps 200 --beta-schedule cosine --noise-type gaussian \
    --hidden-dim 128 --layers 4 --heads 4 --epochs 120 --batch-size 256 \
    --learning-rate 0.0003

echo "=== [4/4] guided sampling sweep $(date +%T) ==="
python3 docs_build/su8_sample_sweep.py "$DIFF/best_bb84_diffusion.pt" "$GNN/best_bb84_gnn.pt"

echo "=== DONE $(date +%T) ==="
