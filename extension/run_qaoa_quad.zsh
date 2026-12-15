#!/bin/zsh

mkdir -p logs_quad results_quad

MAX_JOBS=4
count=0

for dataset in poisson enron congress; do
    for loss in max min fair_max fair_min; do

        echo "Starting $dataset | Quadratic | Loss: $loss"

        python -u qaoa.py \
            --dataset "$dataset" \
            --runtype mc \
            --loss_type "$loss" \
            --mixer_graph complete \
            --num_layers 3 \
            --max_trials 300 \
            --patience 30 \
            --min_delta 1e-4 \
            --output "results_quad/${dataset}_mc_${loss}_p3.csv" \
            > "logs_quad/${dataset}_mc_${loss}_p3.txt" 2>&1 &

        ((count += 1))

        if (( count >= MAX_JOBS )); then
            wait
            count=0
        fi

    done
done

wait

echo "All quadratic experiments finished!"
