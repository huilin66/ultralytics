#!/usr/bin/env bash
# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
#
# InfraParis depth-camera check. InfraParis ships ZED 2 stereo depth aligned with the
# left RGB frame and no aligned thermal stream, so the sensor ladder is RGB / D / RGB+D
# (not the RGB / T / D ladder of R-LiViT).
#
#   e2     YOLO26x RGB, D and RGB+D  -> Table 2 analogue (project runs/infraparis/e2)
#   sweep  five other families, RGB vs RGB+D -> Table 3 analogue (project runs/infraparis/sweep)
#   all    both stages
#
# YOLO26's RGB and RGB+D cells are trained once, in the e2 project, and reused as the
# YOLO26 row of Table 3; the sweep therefore covers the other five families only.
#
# Each seed owns one GPU and runs its cells sequentially. Completed runs are skipped, so
# re-invoking the same command resumes rather than restarts.
#
# Overridable environment variables: PY, DATA, OUT, WORKERS, EPOCHS, BATCH.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/root/miniconda3/envs/mdet/bin/python}
DATA=${DATA:-/srv/nas/home/dataset/InfraParis_mdet}
OUT=${OUT:-$PWD/runs/infraparis}
WORKERS=${WORKERS:-8}
EPOCHS=${EPOCHS:-200}
BATCH=${BATCH:-4}
STAGE=${1:-all}

E2_ITEMS=(b0-rgb b2-depth b4-rgb-d)
SWEEP_ITEMS=(
    yolov8x-rgb yolov8x-rgb-d
    yolov9e-rgb yolov9e-rgb-d
    yolov10x-rgb yolov10x-rgb-d
    yolo11x-rgb yolo11x-rgb-d
    yolo12x-rgb yolo12x-rgb-d
)

for view in data-rgb.yaml data-rgb-d.yaml data-depth.yaml; do
    if [[ ! -f "${DATA}/${view}" ]]; then
        echo "missing ${DATA}/${view}: recreate the modality views before training" >&2
        exit 1
    fi
done
if [[ ! -e "${DATA}/labels/depth" ]]; then
    echo "missing ${DATA}/labels/depth (expected a symlink to labels/rgb)" >&2
    exit 1
fi

launch() {
    local script=$1 project=$2
    shift 2
    local items=("$@")
    for seed in 0 1 2; do
        echo "[gpu ${seed}] ${script} seed ${seed}: ${items[*]} -> ${project}" >&2
        CUDA_VISIBLE_DEVICES=${seed} "${PY}" "tools/${script}" \
            --seed "${seed}" \
            --items "${items[@]}" \
            --data-root "${DATA}" \
            --project "${project}" \
            --workers "${WORKERS}" \
            --epochs "${EPOCHS}" \
            --batch "${BATCH}" &
    done
    wait
}

case "${STAGE}" in
    e2)
        launch run_e2_baselines.py "${OUT}/e2" "${E2_ITEMS[@]}"
        ;;
    sweep)
        launch run_backbone_sweep.py "${OUT}/sweep" "${SWEEP_ITEMS[@]}"
        ;;
    all)
        launch run_e2_baselines.py "${OUT}/e2" "${E2_ITEMS[@]}"
        launch run_backbone_sweep.py "${OUT}/sweep" "${SWEEP_ITEMS[@]}"
        ;;
    *)
        echo "usage: $0 [e2|sweep|all]" >&2
        exit 2
        ;;
esac

echo "[done] ${STAGE} finished; runs under ${OUT}" >&2
