#!/bin/zsh

mkdir -p logs_quad results_quad

MAX_JOBS=8
count=0

for dataset in enron congress; do
    for loss in fair_max fair_min; do

        echo "Starting $dataset | Quadratic | Loss: $loss"

        python -u qaoa.py \
            --dataset "$dataset" \
            --runtype mc \
            --loss_type "$loss" \
            --mixer_graph complete \
            --num_layers 3 \
            --max_trials 600 \
            --patience 600 \
            --min_delta 1e-6 \
            --output "results_quad/${dataset}_mc_${loss}_p3_600iter_1e6patience.csv" \
            > "logs_quad/${dataset}_mc_${loss}_p3_600iter_1e6patience.txt" 2>&1 &

        ((count += 1))

        if (( count >= MAX_JOBS )); then
            wait
            count=0
        fi

    done
done

wait

echo "All quadratic experiments finished!"
