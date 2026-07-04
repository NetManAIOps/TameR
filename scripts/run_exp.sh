#!/bin/bash
# Copyright 2026 Tsinghua University and ByteDance.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
gpu_id=${1:-0}
mode="${2:-both}"  # ['forecast', 'perturb', 'both']
exp_name="${3:-cycle}"
perturb_name="${4:-pertrub_test}"

datasets=("ETTh1" "ETTh2" "ETTm1" "ETTm2" "Weather" "Exchange" "Solar" "Traffic")
models=("TameRStage1" "TameR")
datasets=("ETTh1")
models=("TameR")

for dataset in "${datasets[@]}"; do
    for model in "${models[@]}"; do
        echo "[INFO] Running experiments for dataset: $dataset, model: $model"
        bash scripts/multivariate_forecast/${dataset}_script/${model}.sh "$gpu_id" "$mode" "$exp_name" "$perturb_name";
    done
done