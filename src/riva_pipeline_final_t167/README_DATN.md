# Code chạy model RIVA Track A — bản cuối (tới T167), dùng để tổng hợp ĐATN

Chép từ `~/datn_release` (repo `RIVA_challenge_ISBI_2026`, nhánh `pipeline_v6_best`; commit gốc + file chưa commit: `SOURCE_COMMIT.txt`).
Chỉ có code: KHÔNG có dữ liệu, trọng số (UNI2-h, Co-DETR, NuClick, CellposeSAM, checkpoint LoRA / head), kết quả (`$RIVA3_WORK`, `$RIVA3_OUT` nằm trên server bio-lab).
Hướng dẫn cài / chạy pipeline gốc: `src/README.md`. Script vẽ hình luận văn: `make_*.py` ở gốc thư mục `datn`.

## Kết quả → file code

| Mốc (Kaggle final) | Nội dung | File chính |
|---|---|---|
| 0.18623 | detector riêng (RT-DETR / Center-DETR) → UNI2-h + LoRA → head cây HGB → hậu xử lý | `src/run_all_stage.sh`, `src/stage0..3/` |
| v5 | UNI2-h + LoRA, lớp nền (ms_bgT1) | `src/stage2/t62_mslora.py`, `src/stage2/t34_e2e_lora.py` |
| v6 | head cây HGB, đặc trưng tương đối theo ảnh | `src/stage2/t90_group_tree.py` |
| nút / keepers | gộp điểm detector thành nút | `src/stage2/t76_gnn_context.py` |
| 0.19125 → 0.19864 | detector Co-DETR của đội jht010312 + T134 objectness (ý tưởng Tier66 của đội Kong) | `src/stage1/co-detr/`, `src/experiments/run_top1_det.sh`, `src/stage3/t134_objectness.py`, `src/experiments/run_t134.sh` |
| 0.20663 | v6 + chuẩn hoá conf | `src/experiments/t149_v6_conf.py` |
| T156 | head của thầy (Confidence + cổng, nhánh M / R, Δ bị chặn, SupCon, KL) | `src/stage2/t156_advisor.py`, `src/experiments/run_t156*.sh` |
| **0.22071** | T160: Co-DETR s_c + 0.2 · ý kiến head thầy (học rời, 5 fold) | `src/experiments/t160_fuse.py` |
| T161 | gói pipeline học rời thành 1 model | `src/stage2/t161_e2e_model.py`, `src/experiments/run_t161.sh` |
| T162 / T165 / T166 | ablation nhánh R / A, oracle, bảng đặc trưng | `src/experiments/run_t162.sh`, `t165_checks.py`, `t166_feature_table.py` |
| **0.21978** | T167: học ĐẦU-CUỐI (UNI2-h + LoRA + head v5 + head thầy, 1 optimizer), full train, 1 file model | `src/stage2/t167_e2e_train.py`, `src/stage2/t167_model.py`, `src/experiments/run_t167_full.sh` (theo fold: `run_t167.sh`) |

Chấm điểm chính thức (mAP50-95 của cuộc thi): `riva_metrics/riva3c_tester.py`, `src/stage3/t51_submit.py`.
