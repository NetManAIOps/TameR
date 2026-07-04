#!/bin/bash
# Copyright (c) 2024 Huawei Technologies Co., Ltd
# Copyright 2026 Tsinghua University and ByteDance.
# SPDX-License-Identifier: MIT
#
# This file has been modified by Tsinghua University and ByteDance on 2026-06-02.
#
# Original file was released under the MIT License, with the full license text
# available at LICENSE.
#
# This modified file is released under the same license.
#
export CUDA_VISIBLE_DEVICES=${1:-0}
mode="${2:-forecast}"  # ['forecast', 'perturb', 'both']
exp_name="${3:-cycle}"

cycle=512
model_name="TameRStage1"
model_type="linear"
seq_len=96
lr=0.01
pred_lens=(96 192 336 720)


if [ "$mode" == "forecast" ] || [ "$mode" == "both" ]; then

    echo "[INFO] Running stage-1 training..."
    for pred_len in "${pred_lens[@]}"; do
        python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" --data-name-list "Exchange.csv" --strategy-args "{\"horizon\": $pred_len}" --model-name "time_series_library.$model_name" --model-hyper-params "{\"batch_size\": 256, \"d_model\": 64, \"horizon\": $pred_len, \"lr\": $lr, \"norm\": true, \"seq_len\": $seq_len}" --adapter "transformer_adapter" --gpus 0 --num-workers 1 --timeout 60000 --save-path "Exchange/$model_name-$model_type" --cycle $cycle --exp_name $exp_name --model_type $model_type
    done
fi

