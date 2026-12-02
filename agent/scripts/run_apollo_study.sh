#!/usr/bin/env bash
# Run the shared Apollo S1 fit, all three S3 seeds, frozen tests and delay comparison.
# Activate the repository environment before invoking this script.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash agent/scripts/run_apollo_study.sh NEW_OUTPUT_DIRECTORY [POLICY_CONFIG]" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
study=$1
policy_config=${2:-agent/configs/s3_apollo_2_per_m.json}
[[ -r "$policy_config" ]] || { echo "Unreadable S3 recipe: $policy_config" >&2; exit 2; }
command -v mun-agent >/dev/null
mkdir "$study"

vehicle=simulator/configs/apollo.json
configs=agent/configs
for row in "train 170 200 base" "dev 180 50 base" "holdout 190 50 base" "prefill 240 400 s3_prefill"; do
    read -r split seed count recipe <<< "$row"
    mun-agent collect --config "$configs/$recipe.json" --sim-config "$vehicle" \
        --episodes "$count" --seed "$seed" --device cpu --out "$study/$split" > "$study/$split.log" 2>&1
done
mun-agent fit-deterministic --config "$configs/s1-contact.json" --sim-config "$vehicle" \
    --data "$study/train" --dev-data "$study/dev" --seed 31 --device cpu --out "$study/wm" > "$study/wm.log" 2>&1
python agent/scripts/evaluate_apollo.py --root "$study" --stage world-model --out "$study/wm-heldout"
mun-agent prepare-nominal --sim-config "$vehicle" --validation "$study/validation.json" --test "$study/test.json"
bash agent/scripts/launch_seeds.sh --config "$policy_config" --device cpu --jobs-per-device 3 --seeds 31,32,33 \
    --world-model "$study/wm/best.pt" --data "$study/prefill" --validation "$study/validation.json" --out-root "$study"
runs=(--run "$study/seed-31" --run "$study/seed-32" --run "$study/seed-33")
mun-agent report "${runs[@]}" --validation "$study/validation.json" --test "$study/test.json" --device cpu --out "$study/report"
mun-agent plot "${runs[@]}" --out "$study/curve.png"
python agent/scripts/evaluate_apollo.py --root "$study" --stage policies --out "$study/frozen"
python tests/check_ksp_checkpoint.py --checkpoint "$study/frozen/policy.pt" --out "$study/fake-krpc"
python tests/check_ksp_checkpoint.py --checkpoint "$study/frozen/bc-only.pt" --out "$study/fake-krpc-bc"
