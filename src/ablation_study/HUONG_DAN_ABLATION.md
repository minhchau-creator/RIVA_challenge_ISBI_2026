# Ablation study (pipeline 3)

Script đặt trong thư mục này, chạy từ gốc repo. Script tự thêm `src` vào `sys.path`.

| Script | Câu hỏi | Kết quả |
|---|---|---|
| `t58_report.py` | P / R / F1 phát hiện, phân loại, đầu cuối, mAP từng lớp của một hệ thống | `<RIVA3_OUT>/t58_report/` |
| `t59_error_analysis.py` | Tế bào bị sót thuộc lớp nào, mAP mất ở đâu (vị trí / bỏ sót / phân loại / nền) | `<RIVA3_OUT>/t59_errors/` |
| `t60_feature_importance.py` | Nhóm đặc trưng nào quan trọng cho phân loại (Shapley theo nhóm, linear probe) | `<RIVA3_OUT>/t60_importance/` |
| `t61_smoke_ideas.py` | Smoke test tiềm năng ý tưởng trước khi train thật: mật độ, p_obj, head phân cấp, đa tỉ lệ | `<RIVA3_OUT>/t61_smoke/` |

## Tầm quan trọng đặc trưng: 3 tầng bằng chứng

FusionNet (tầng 3) nhận 4 nguồn: token nhân (Q), token tế bào, token ngữ cảnh và xám + FFT.
Hình thái (mask CellposeSAM), CLS UNI2-h, xác suất LoRA và det_score chỉ đi vào vector nút của tầng 4.

```bash
mkdir -p logs
# 1) Shapley theo nhóm: model đã train, không train lại
python src/ablation_study/t60_feature_importance.py stage3 --repeats 3 2>&1 | tee logs/t60_stage3.log
RIVA3_NF=<thư mục node_feats đã dùng khi train model> \
python src/ablation_study/t60_feature_importance.py stage4 --model_name C_s0 2>&1 | tee logs/t60_stage4.log

# 2) Linear probe: thông tin mỗi nhóm tự chứa
python src/ablation_study/t60_feature_importance.py probe 2>&1 | tee logs/t60_probe.log

# 3) Train lại tầng 3, bỏ hẳn một nguồn (chỉ cho nhóm cần xác nhận). So sánh dòng "OOF (train): macro-F1 8 nhãn"
for s in ctx fft; do
  RIVA3_ST3=stage3_no_$s python -u src/t32_stage3.py --drop $s 2>&1 | tee logs/t32_no_$s.log
done
```

`--drop nuc` bỏ crop nhân: Q lấy từ token tế bào.
Checkpoint lưu `drop_src`, nên t33 và t34 dựng lại đúng model.

## Kết quả đã có

**StainNet** (UNI2-h LoRA, fold 0, cùng chia fold và cùng tham số; `t57_lora_folds.py --stain`, `t55_lora_cls.py --stain`)

| | macro-F1 fold 0 | macro-F1 val RIVA | mAP50-95 val (RT-DETR) |
|---|---|---|---|
| Không StainNet | 0,390 | 0,368 | 0,1633 |
| Có StainNet | 0,372 | 0,343 | 0,1616 |

Kết luận: StainNet không giúp, nên bỏ. Việc bỏ StainNet cũng gỡ được checkpoint `riva_cric_finetuned`, vốn có dữ liệu CRIC.
