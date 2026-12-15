

#!/bin/zsh

mkdir -p logs/mst
for loss in max min fair_max fair_min; do
    echo "Starting Poisson | Loss: $loss"

    python -u qaoa.py \
        --dataset poisson \
        --runtype aon \
        --loss_type "$loss" \
        --mixer_graph mst \
        --num_layers 3 \
        --max_trials 300 \
        --patience 50 \
        --min_delta 1e-3 \
        --output "results/poisson_${loss}_p3_mst.csv" \
        > "logs/mst/poisson_${loss}_p3_mst.txt" 2>&1 &
done

wait

echo "All Poisson experiments finished!"
