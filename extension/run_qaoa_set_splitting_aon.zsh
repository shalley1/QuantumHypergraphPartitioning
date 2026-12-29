
#!/bin/zsh

mkdir -p logs results

MAX_JOBS=4
count=0

for dataset in enron congress; do
    for loss in max_cut fair_max_cut; do

        echo "Starting $dataset | AoN | Loss: $loss"

        python -u qaoa.py \
            --dataset "$dataset" \
            --runtype aon \
            --loss_type "$loss" \
            --mixer_graph complete \
            --num_layers 3 \
            --max_trials 300 \
            --patience 50 \
            --min_delta 1e-5 \
            --output "results/${dataset}_aon_${loss}_p3_300iter_50patience_1e5delta.csv" \
            > "logs/${dataset}_aon_${loss}_p3_300iter_50patience_1e5delta.txt" 2>&1 &

    done
done

wait

echo "All AoN Max Cut/Fair Cut experiments finished!"
