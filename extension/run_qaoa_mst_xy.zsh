#!/bin/zsh

mkdir -p logs_quad_xy results_quad_xy
mkdir -p logs_quad_mst results_quad_mst

MAX_JOBS=4
count=0

# ------------------------------------------------------------
# Experiment 1: Quadratic cost unitary + XY mixer
# ------------------------------------------------------------

for dataset in poisson; do
    for loss in max fair_max; do

        echo "Starting $dataset | Quadratic | XY | Loss: $loss"

        python -u qaoa.py \
            --dataset "$dataset" \
            --runtype mc \
            --loss_type "$loss" \
            --mixer xy \
            --mixer_graph complete \
            --num_layers 3 \
            --max_trials 300 \
            --patience 30 \
            --min_delta 1e-4 \
            --output "results_quad_xy/${dataset}_mc_xy_${loss}_p3.csv" \
            > "logs_quad_xy/${dataset}_mc_xy_${loss}_p3.txt" 2>&1 &

        ((count += 1))

        if (( count >= MAX_JOBS )); then
            wait
            count=0
        fi

    done
done

wait
count=0

echo "All quadratic XY experiments finished!"


# ------------------------------------------------------------
# Experiment 2: Quadratic cost unitary + MST mixer graph
# ------------------------------------------------------------

for dataset in poisson; do
    for loss in max fair_max; do

        echo "Starting $dataset | Quadratic | MST | Loss: $loss"

        python -u qaoa.py \
            --dataset "$dataset" \
            --runtype mc \
            --loss_type "$loss" \
            --mixer_graph mst \
            --num_layers 3 \
            --max_trials 300 \
            --patience 30 \
            --min_delta 1e-4 \
            --output "results_quad_mst/${dataset}_mc_mst_${loss}_p3.csv" \
            > "logs_quad_mst/${dataset}_mc_mst_${loss}_p3.txt" 2>&1 &

        ((count += 1))

        if (( count >= MAX_JOBS )); then
            wait
            count=0
        fi

    done
done

wait

echo "All quadratic MST experiments finished!"
echo "All experiments finished!"
