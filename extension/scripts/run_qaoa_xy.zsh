
#!/bin/zsh

mkdir -p logs/xy
for loss in max min fair_max fair_min; do
    echo "Starting Congress | Loss: $loss"

    python -u qaoa.py \
        --dataset congress \
        --runtype aon_xy \
        --loss_type "$loss" \
        --mixer_graph complete \
        --num_layers 3 \
        --max_trials 300 \
        --patience 50 \
        --min_delta 1e-3 \
        --output "results/congress_${loss}_p3_xy.csv" \
        > "logs/xy/congress_${loss}_p3.txt" 2>&1 &
done

wait

echo "All Congress experiments finished!"
