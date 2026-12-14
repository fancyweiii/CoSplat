#!/usr/bin/env bash
set -euo pipefail

checkpoint=${1:-dtu.ckpt}
output_dir=${OUTPUT_DIR:-outputs/test/dtu/views2}
dtu_official=${DTU_OFFICIAL:-/path/to/dtu/official/evaluation/data}
dataset_root=${ROOT:-datasets/dtu}
dtu_test_root=${DTU_TEST_ROOT:-/path/to/dtu/offcial/test/data}
index_path=${INDEX_PATH:-assets/dtu_2_views.json}
min_view_support=${MIN_VIEW_SUPPORT:-3}
mask_dilation_radius=${MASK_DILATION_RADIUS:--1}
eval_device=${EVAL_DEVICE:-auto}

time_stamp=$(date +%Y-%m-%d-%H-%M-%S)
mkdir -p log

python -m src.main +experiment=dtu_official \
  checkpointing.pretrained_model="${checkpoint}" \
  dataset.test_chunk_interval=1 \
  dataset.roots="[${dataset_root}]" \
  dataset.load_masks=true \
  dataset.image_shape="[512,640]" \
  dataset/view_sampler=evaluation \
  dataset.view_sampler.index_path="${index_path}" \
  dataset.view_sampler.num_context_views=2 \
  model.encoder.upsample_factor=4 \
  model.encoder.lowest_feature_resolution=4 \
  mode=test \
  surface.tsdf_gs.enable_reprojection_filter=false \
  output_dir="${output_dir}" \
  test.compute_scores=true \
  test.save_image=true \
  test.save_gaussian=true \
  test.save_depth=true \
  test.export_mesh=true \
  test.depth_mode=depth \
  2>&1 | tee "log/Test_DTU_2_views_${time_stamp}.log"

python scripts/batch_eval_dtu_raw.py \
  --mesh_root "${output_dir}" \
  --dtu_test_root "${dtu_test_root}" \
  --dtu_official "${dtu_official}" \
  --image_shape 512 640 \
  --min_view_support "${min_view_support}" \
  --mask_dilation_radius "${mask_dilation_radius}" \
  --device "${eval_device}"


