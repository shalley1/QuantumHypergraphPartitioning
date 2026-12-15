#!/bin/zsh

mkdir -p logs_quad results_quad

MAX_JOBS=4
count=0

for dataset in poisson enron congress; do
    for loss in max_cut fair_max_cut; do

        echo "Starting $dataset | Quadratic | Loss: $loss"

        python -u qaoa.py \
            --dataset "$dataset" \
            --runtype mc \
            --loss_type "$loss" \
            --mixer_graph complete \
            --num_layers 3 \
            --max_trials 300 \
            --patience 30 \
            --min_delta 1e-5 \
            --output "results_quad/${dataset}_mc_${loss}_p3_300iter_30patience_1e5delta.csv" \
            > "logs_quad/${dataset}_mc_${loss}_p3_300iter_30patience_1e5delta.txt" 2>&1 &

        ((count += 1))

        if (( count >= MAX_JOBS )); then
            wait
            count=0
        fi

    done
done

wait

echo "All quadratic Max Cut experiments finished!"
