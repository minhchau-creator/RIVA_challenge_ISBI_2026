"""T167 — HUẤN LUYỆN ĐẦU-CUỐI: UNI2-h + LoRA → head v5 → head của thầy, trong MỘT vòng lặp với MỘT optimizer.
Hình minh hoạ: outputs/pipeline_3/figure_t167_e2e.png (script: make_figure_t167_e2e.py).

╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ BẢN ĐỒ: hộp trên hình  →  chỗ trong code                                                             ║
╠══════════════════════════════════════════════════════════════════════════════════════════════════════╣
║ "Ảnh + nút (điểm nhân)"                 → keepers.csv (đọc ở đầu train() / predict())                  ║
║ "Crop quanh nút"                         → NodeSet.__getitem__ (khi train) và encode() (khi đánh giá)   ║
║ "UNI2-h ViT-H/14 ❄" + "LoRA ● học"      → build_encoder() tạo; fwd() chạy (model.encode)              ║
║ "Head v5 ● học" → B                     → fwd() (model.norm + model.cls) + joint9()                   ║
║ "PCA 64 chiều ❄" → z_P                  → BƯỚC [0] fit PCA; trong vòng lặp: zP = (z − mu) @ W.T        ║
║ "Bộ đệm mọi nút train"                  → Zc, Bc (BƯỚC [0]); img_means() đọc; cuối mỗi batch ghi đè    ║
║ "So trong ảnh (sống, 73)"               → BƯỚC [2]-b trong vòng lặp (X, rồi chuẩn hoá median / IQR)    ║
║ "Ý kiến v5 (v5_in, 17) + logit p_tb"    → v5_in_t(), ptb_logit()                                     ║
║ "Đặc trưng hằng số ❄" (NuClick, M, A)   → feats() của t156 ở BƯỚC [0] → mảng NCs, M, A                ║
║ "Head của thầy (AdvisorHead)"           → class AdvisorHead trong t156_advisor.py (dùng lại nguyên)     ║
║ 5 hộp "Loss" + "L = tổng"               → BƯỚC [2]-d trong vòng lặp (l_ce, l_conf, l_sup, l_kl, l_v5)  ║
║ Mũi tên đỏ "gradient"                   → loss.backward() + opt.step() ở BƯỚC [2]-e                    ║
║ Khung "Suy luận (val / test)"           → predict() + write_pred(), rồi t160_fuse.py ghép với Co-DETR  ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝

Ý TƯỞNG CHÍNH (khác T156 ở đâu?)
  T156 (bản 0.22071): UNI2-h đóng băng → tính sẵn z và ý kiến v5 ra file → head thầy học trên các con số cố định đó.
  T167 (bản này)    : ảnh crop đi qua UNI2-h + LoRA NGAY TRONG lúc train → head thầy → loss → loss.backward()
                      → gradient chảy ngược qua head thầy, qua head v5, vào tận LoRA của UNI2-h. Mọi khối học CÙNG LÚC.

NHỮNG GÌ VẪN LÀ HẰNG SỐ (không học, không có gradient)
  - Vị trí nút (detector RT-DETR / Co-DETR), NuClick, Tier66, CellposeSAM: tính sẵn từ trước (giống T156),
    vì mask theo point prompt không lấy đạo hàm được và không đủ GPU để học chung.
  - "Trung bình theo ảnh" (để tính đặc trưng 'so với các tế bào khác trong cùng ảnh'): lấy từ BỘ ĐỆM.
    Lý do: 1 ảnh có ~150 nút, không thể đưa cả 150 crop qua ViT-H có gradient trong 11 GB → mỗi batch chỉ 8 crop có gradient,
    trung bình của cả ảnh đọc từ bộ đệm (giá trị mới nhất của từng nút). Khi đánh giá / dự đoán thì tính lại chính xác.

KHỞI TẠO
  LoRA + head v5 lấy từ checkpoint v5 của fold f; head thầy mới tinh với Δ = 0
  → ở bước 0 cả mô hình cho kết quả GIỐNG HỆT v5 → mốc so sánh đo ngay trong lần chạy.

HAI CHẾ ĐỘ
  (a) theo fold (thí nghiệm, experiments/run_t167.sh): học trên 4/5 ảnh train, chấm trên 1/5 giữ lại.
  (b) --full (MODEL DÙNG THẬT, experiments/run_t167_full.sh): học trên MỌI ảnh train, số bước cố định;
      theo dõi bằng val (11 slide, KHÔNG dùng để học) chấm ĐÚNG như T160: s′_c = logit s_c (Co-DETR) + w · (log q_c − TB), w = 0.2
      → con số so thẳng được với bản học rời 0.22071 (val .2500). Lưu <WORK>/t76/<save>/<tag>/full_i<init>.pt;
      stage2/t167_model.py gói nó thành MỘT file model + hàm predict ảnh → file nộp.

Chạy:
  python -u src/stage2/t167_e2e_train.py train   --folds 0 --tag e2e_mrel_r_vk
  python -u src/stage2/t167_e2e_train.py predict --folds 0 --tag e2e_mrel_r_vk --name E2E_T167
  python -u src/stage2/t167_e2e_train.py train   --full --init_fold 0 --tag e2e_full
  python -u src/stage2/t167_e2e_train.py predict --full --tag e2e_full --members full_i0 --name E2E_T167_FULL

Ký hiệu dùng trong code:
  nút      = một điểm detector đề xuất là nhân tế bào (đã gộp các điểm trùng, t76).
  Y        = nhãn của nút: 0..7 = 8 lớp Bethesda của RIVA, 8 (= BG) = "nền" (không trùng tế bào nào có nhãn).
  B        = log xác suất CHUNG 9 lớp do head v5 đưa ra: 8 cột đầu = log p(lớp c VÀ là tế bào), cột 9 = log p(nền).
  p_tb     = xác suất "là tế bào" = 1 − p(nền).
  z        = vector đặc trưng UNI2-h của crop (CLS token; ms_bgT1 có 1 góc nhìn → 1536 chiều).
  z_P      = z sau PCA còn 64 chiều.
  Δ        = phần head thầy CỘNG THÊM vào logit của v5 (logit cuối = B + Δ).
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

_S = Path(__file__).resolve().parents[1]
for _p in (_S, _S / "stage1", _S / "stage2", _S / "stage3", _S / "experiments"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from config import WORK, OUT, N_FOLDS, SEED, CLASSES, ANN_DIR, images_of   # noqa: E402
from t76_gnn_context import root, aligned, softmax   # noqa: E402
from t74_gnn_dedup import fold_map
import t62_mslora as T62
from t34_e2e_lora import lora_backbone, lora_state, reset_lora, AMP_DT
from t156_advisor import AdvisorHead, feats, add_v5, cls_mix, cls_diag, logprior_t, run_model, BG

N_CLS = len(CLASSES)          # 8 lớp Bethesda của RIVA
RES = OUT / "t167_e2e"        # nơi ghi bảng lịch sử đánh giá (history.csv)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# T169 — ABLATION NHÁNH (--ablate): tắt nhánh bằng cách đưa hằng số 0 vào đúng các cột, cả lúc train lẫn lúc dự đoán.
#   m : nhánh M  = Tier66 + NuClick SO TRONG ẢNH (154 cột, qua cổng Confidence). NuClick 11 của Confidence head vẫn giữ.
#   r : nhánh R, phần 'so trong ảnh' = z_P − TB ảnh (64) + log p − TB ảnh (9) → cột R[:, :dz + 9]
#   a : A (5)    = hình thái / mật độ nhân CellposeSAM so với ảnh          → cột R[:, dz + 9 : dz + 14]
#   Ý kiến v5 (17 cột cuối của R) luôn giữ. Sau chuẩn hoá median / IQR, 0 = giá trị trung vị → cột không còn mang thông tin.
#   Giá trị ablate lưu trong checkpoint ("ablate") → predict tự áp dụng đúng. Mặc định "" = model đầy đủ (bản nộp T167).
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
def apply_ablate(M, R, ab, dz):
    """Nhân M, R với mặt nạ 0/1 theo ab ⊆ {m, r, a}. Nhận numpy hoặc torch (giữ gradient của các cột còn lại)."""
    if not ab:
        return M, R
    mm = np.full(M.shape[1], 0.0 if "m" in ab else 1.0, np.float32); mr = np.ones(R.shape[1], np.float32)
    if "r" in ab:
        mr[:dz + 9] = 0
    if "a" in ab:
        mr[dz + 9:dz + 14] = 0
    if torch.is_tensor(R):
        return M * torch.as_tensor(mm, device=M.device, dtype=M.dtype), R * torch.as_tensor(mr, device=R.device, dtype=R.dtype)
    return (M * mm).astype(np.float32), (R * mr).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: hộp "UNI2-h ViT-H/14 ❄" + hộp "LoRA rank 2 ● học" + hộp "Head v5 ● học"
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# Dựng UNI2-h + LoRA + head v5 từ checkpoint.
def build_encoder(ck, dev, train):
    """Dựng lại đúng mô hình v5 của một fold từ checkpoint t62.
    ck    : checkpoint (dict) — chứa trọng số LoRA ("lora") và các lớp đầu ra của v5 ("heads" hoặc "v5heads").
    train : True → bật gradient checkpointing (tiết kiệm bộ nhớ GPU khi lan truyền ngược qua ViT-H).
    Trả về: bb = UNI2-h có gắn LoRA, model = bb + head v5, views = cấu hình góc nhìn, meta = thông tin để lưu lại."""
    views = T62.parse_views(ck["views"])                                      # vd ["ctx:256:224", "nuc:64:112"]
    T62.NBRM[0], T62.NBRM[1] = float(ck.get("nbr_mask") or 0.0), int(ck.get("nbr_dilate") or 2)   # tuỳ chọn che nhân hàng xóm (thường = 0)
    assert not (ck.get("hier") and ck.get("bg")), "chưa hỗ trợ hier + bg"
    bb = lora_backbone(ck["backbone"], dev, ck["rank"], ckpt=train)            # UNI2-h: trọng số gốc ĐÓNG BĂNG, chỉ LoRA (q, k, v) được học
    model = T62.MSLoRA(bb, len(views), bool(ck["hier"]), bool(ck["obj"]), bool(ck.get("obj_mlp")), bool(ck.get("bg"))).to(dev)
    reset_lora(bb, ck["lora"])                                                # nạp LoRA đã học của v5 fold f
    model.load_state_dict(ck["heads"] if "heads" in ck else ck["v5heads"], strict=False)   # nạp head v5 (LayerNorm + Linear 9 lớp)
    meta = {k: ck.get(k) for k in ("views", "backbone", "rank", "hier", "obj", "obj_mlp", "bg", "nbr_mask", "nbr_dilate")}
    return bb, model, views, meta


# Ghép đầu ra thành xác suất 9 lớp.
def joint9(model, out, ob):
    """HÌNH: đầu ra của hộp "Head v5" → B = log xác suất CHUNG 9 lớp (8 lớp tế bào + nền).
    Model v5 của mình dùng bản 'bg' (lớp thứ 9 = nền) → chỉ cần log_softmax 9 lớp.
    Nhánh còn lại (model cũ không có lớp nền) ghép p(lớp) với p_tb từ head objectness."""
    out = out.float()
    if model.bg:
        return F.log_softmax(out, 1)
    lc = T62.leaf_logp(out, model.hier)                                       # log p(lớp c), 8 cột
    if ob is None:
        lpt, l1m = out.new_full((len(out),), math.log(0.999)), out.new_full((len(out),), math.log(0.001))
    else:
        lpt, l1m = F.logsigmoid(ob.float()), F.logsigmoid(-ob.float())         # log p_tb, log (1 − p_tb)
    return torch.cat([lc + lpt[:, None], l1m[:, None]], 1)


# Chạy xuôi một lô crop: ra z và ý kiến v5.
def fwd(model, xs, dev):
    """HÌNH: mũi tên "Crop" → "UNI2-h + LoRA" → "z" → "Head v5" → "B".
    Một lượt xuôi qua backbone + head v5. Chạy trong autocast (fp16 trên RTX 2080 Ti) cho nhanh / ít bộ nhớ.
    QUAN TRỌNG: hàm này KHÔNG có torch.no_grad → khi gọi trong vòng lặp train, z và B giữ đồ thị gradient,
    nên loss tính sau đó sẽ lan truyền ngược được vào LoRA."""
    with torch.autocast(dev.type, dtype=AMP_DT, enabled=dev.type == "cuda" and AMP_DT != torch.float32):
        z = model.encode(xs)                                                  # z: (số crop, 1536 × số góc nhìn) — CLS của từng góc nhìn ghép lại
        h = model.norm(z)                                                     # LayerNorm của head v5
        out = model.cls(h)                                                    # Linear → 9 logit
        ob = model.obj(h).squeeze(-1) if model.obj is not None else None     # (chỉ dùng nếu model không có lớp nền)
    return z.float(), joint9(model, out, ob)


# Mã hoá nhiều nút, không tính gradient.
@torch.no_grad()
def encode(model, names, XY, idx, views, dev, bs=64, desc=""):
    """Mã hoá HÀNG LOẠT các nút idx, KHÔNG gradient, KHÔNG tăng cường (dùng cho: tạo bộ đệm, đánh giá, dự đoán).
    Làm theo từng ảnh: mở ảnh 1 lần, cắt crop cho mọi nút của ảnh đó, chạy theo lô bs crop.
    Trả về: Z = z thô (float16, tiết kiệm RAM), B = log p chung 9 lớp (float32)."""
    was = model.training; model.eval()
    Z, B = None, np.zeros((len(idx), N_CLS + 1), np.float32); t0 = time.time()
    grp = pd.Series(names[idx]).groupby(names[idx], sort=False).indices        # tên ảnh -> vị trí các nút của ảnh đó
    for k, (n, pos) in enumerate(grp.items()):
        img = T62.raw_image(n)                                                # ảnh gốc (đã cache dạng .npy)
        lab = T62.mask_image(n) if T62.NBRM[0] > 0 else None
        for i in range(0, len(pos), bs):
            p = pos[i:i + bs]
            xs = [x.to(dev) for x in T62.make_views(img, XY[idx[p]], views, 0, None, None, None, lab)]   # crop theo các góc nhìn
            z, b = fwd(model, xs, dev)
            Z = np.zeros((len(idx), z.shape[1]), np.float16) if Z is None else Z
            Z[p] = z.cpu().numpy().astype(np.float16); B[p] = b.cpu().numpy()
        if desc and (k % 100 == 0 or k == len(grp) - 1):
            print(f"   [{desc}] mã hoá {k + 1}/{len(grp)} ảnh, {len(idx)} nút ({time.time() - t0:.0f}s)", flush=True)
    model.train(was)
    return Z, B


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: hộp "Ý kiến v5 (v5_in, 17) + logit p_tb (cho Confidence)"
#   Các phép biến đổi KHÔNG có tham số, viết bằng torch để gradient đi qua được (bản numpy cũ ở t156 thì không).
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# Đổi ý kiến v5 thành 17 số đầu vào, vẫn giữ gradient.
def v5_in_t(B):
    """Ý kiến v5 đưa VÀO head thầy (17 số): log p 9 lớp + log p(lớp c | là tế bào) 8 lớp, cắt về [-12, 0], chia 4.
    Giống hệt t156_advisor.v5_in_feats (đã kiểm tra khớp số), chỉ khác là khả vi."""
    P = B.exp()
    cell = P[:, :BG].sum(1, keepdim=True).clamp(min=1e-8)                    # p_tb = tổng 8 lớp tế bào
    Lc = (torch.log(P[:, :BG].clamp(min=1e-12)) - torch.log(cell)).clamp(-12, 0)   # log p(c | tb)
    return torch.cat([B.clamp(-12, 0), Lc], 1) / 4.0


# Logit 'là tế bào'.
def ptb_logit(B):
    """logit của p_tb (= 1 − p_nền). Đưa vào Confidence head và khối hợp nhất (giống conf_of của t76: logit(plab))."""
    return torch.logit((1 - B[:, BG].exp()).clamp(1e-6, 1 - 1e-6))


def ptb_logit_np(B):
    """Như ptb_logit nhưng bằng numpy (dùng khi đánh giá / dự đoán, không cần gradient)."""
    p = np.clip(1 - np.exp(B[:, BG]), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: hộp "Bộ đệm mọi nút train" → mũi tên xám chấm → hộp "So trong ảnh"
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# Trung bình theo ảnh, lấy từ bộ đệm.
def img_means(Bc, Zc, groups, gid):
    """Tính "trung bình của cả ảnh" cho từng nút trong batch, đọc từ BỘ ĐỆM (không gradient).
      Bc, Zc : bộ đệm B và z_P của MỌI nút train.
      groups : mã ảnh -> vị trí các nút của ảnh đó.   gid : mã ảnh của từng nút trong batch.
    Trung bình có TRỌNG SỐ p_tb (nút giống nền ít ảnh hưởng) — giống image_rel của t90 / head T156.
    Trả về: mz = TB z_P của ảnh, mL = TB log p của ảnh (mỗi nút một dòng)."""
    mz = np.zeros((len(gid), Zc.shape[1]), np.float32); mL = np.zeros((len(gid), Bc.shape[1]), np.float32)
    for g in np.unique(gid):
        ix = groups[g]                                                        # mọi nút của ảnh g
        P = np.exp(Bc[ix]); w = np.clip(P[:, :BG].sum(1), 1e-3, None); w = w / w.sum()   # trọng số = p_tb, chuẩn hoá tổng = 1
        s = gid == g                                                          # các nút trong batch thuộc ảnh g
        mz[s] = w @ Zc[ix]; mL[s] = w @ np.clip(Bc[ix], -12, 0)
    return mz, mL


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: hộp loss "λ_s = 0.1 · SupCon trên e (hàng đợi 1024)" — Contrastive loss của thầy
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# SupCon dùng hàng đợi các mẫu gần đây.
def supcon_q(e, y, Qe, Qy, t=0.1):
    """Supervised Contrastive loss: kéo embedding e của các tế bào CÙNG lớp lại gần nhau, đẩy khác lớp ra xa.
      neo   = nút có nhãn trong batch;  dương = nút cùng lớp;  nút nền chỉ đóng vai âm.
    Vì mỗi batch chỉ 8 crop (ít cặp cùng lớp), ghép thêm HÀNG ĐỢI Qe / Qy = embedding của các batch trước (không gradient)."""
    E = torch.cat([e, Qe]) if Qe is not None else e
    Y = torch.cat([y, Qy]) if Qy is not None else y
    s = e @ E.t() / t                                                         # độ giống cosine / nhiệt độ
    n = len(e); self_ = torch.zeros_like(s, dtype=torch.bool); self_[torch.arange(n), torch.arange(n)] = True
    s = s.masked_fill(self_, -1e4)                                            # bỏ cặp (chính nó, chính nó)
    pos = (y[:, None] == Y[None]) & ~self_ & (y[:, None] != BG)               # cặp dương
    lp = s - torch.logsumexp(s, 1, keepdim=True)
    k = pos.sum(1); ok = k > 0                                                # chỉ tính neo có ít nhất 1 cặp dương
    return -(lp * pos).sum(1)[ok].div(k[ok]).mean() if ok.any() else s.new_zeros(())


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: hộp "Crop quanh nút (lật / xoay, jitter màu)" — dữ liệu cho vòng lặp train
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# Bộ dữ liệu: cắt crop quanh từng nút.
class NodeSet(torch.utils.data.Dataset):
    """Mỗi phần tử = 1 nút: trả về crop theo các góc nhìn của checkpoint (ms_bgT1: 1 góc nhìn ctx 224 px) + chỉ số nút i.
    Tăng cường dữ liệu: lật / xoay ngẫu nhiên (k ∈ 0..7) và jitter độ sáng / tương phản / bão hoà."""

    def __init__(self, names, XY, views, jitter):
        self.names, self.XY, self.views, self.jitter = names, XY, views, jitter

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        k = int(np.random.randint(8))                                         # 1 trong 8 phép lật / xoay
        jit = tuple(np.random.uniform(1 - self.jitter, 1 + self.jitter, 3)) + (0.0,) if self.jitter else None
        n = self.names[i]
        xs = T62.make_views(T62.raw_image(n), self.XY[i:i + 1], self.views, k, jit, None, None,
                            T62.mask_image(n) if T62.NBRM[0] > 0 else None)
        return [x[0] for x in xs] + [i]                                       # i: để biết nút nào (lấy nhãn, đặc trưng hằng số)


def _seed_worker(w):
    np.random.seed((torch.initial_seed() + w) % 2 ** 32)                     # mỗi worker một hạt ngẫu nhiên khác nhau


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: khung "Suy luận" — dùng chung cho (i) theo dõi val khi train --full, (ii) predict --full.
#   Chấm ĐÚNG như T160 (bản 0.22071): nút = nút Co-DETR top-1 (keepers val / test), s_c = điểm Co-DETR tại nút,
#   logit s′_c = logit s_c + w · (log q_c − TB_c log q_c), w = 0.2 → ghi dòng (top-8 lớp, box 100, dedup 8 px) → mAP chính thức.
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
COLS = ["image_filename", "x", "y", "width", "height", "conf", "class"]


# Chuẩn bị dữ liệu val / test tại các nút của Co-DETR.
def codetr_set(D, K, nt, base, limit=0):
    """Nút val + test (phần sau phần train của keepers) + mọi thứ cố định để chấm / ghi file nộp.
    limit > 0 (chạy thử): chỉ N ảnh đầu của MỖI split."""
    from t147_s1_diag import q_raw
    Ke = K.iloc[nt:].copy(); Ke["_row"] = np.arange(nt, len(K)); Ke = Ke.reset_index(drop=True)   # _row: số hàng trong keepers (đọc t66 / nc / morph)
    splits = sorted(Ke.split.unique())
    if limit:
        keep = [n for s in splits for n in sorted(Ke.image_filename[Ke.split == s].unique())[:limit]]
        Ke = Ke[Ke.image_filename.isin(keep)].reset_index(drop=True)
    det = np.clip(aligned(base, Ke, splits).det_score.to_numpy(np.float64), 1e-6, 1 - 1e-6)            # điểm det Co-DETR (đầu vào Confidence)
    s = np.clip(q_raw(Ke, pd.read_csv(WORK / "raw_top1cls.csv")), 1e-4, 1 - 1e-4)                     # s_c: điểm lớp Co-DETR tại nút
    val = (Ke.split == "val").to_numpy()
    gt = pd.read_csv(ANN_DIR / "val.csv")[COLS[:5] + ["class"]]; gt = gt[gt.image_filename.isin(set(Ke.image_filename[val]))]
    return dict(K=Ke, sl=Ke._row.to_numpy(), ldet=np.log(det / (1 - det)).astype(np.float32), Ls=np.log(s) - np.log1p(-s), val=val,
                fin=Ke.image_filename.isin(set(images_of("final"))).to_numpy() & ~val, gt=gt)


# Chạy cả mô hình cho một nhóm nút.
def head_q(model, views, head, dz, pmu, pW, S, E, idx, D, dev, lp, bs=64, desc="", ablate=""):
    """Chạy CẢ mô hình (không gradient) cho các nút E['K'].iloc[idx] — idx phải gồm TRỌN ảnh (vì có đặc trưng 'so trong ảnh').
    Trả Q = [p_tb · q(c | tb) (8) | p_nền] (q của head thầy, p_tb của head v5) và B (log p 9 lớp của head v5)."""
    Ks = E["K"].iloc[idx].reset_index(drop=True)
    Zr, Be = encode(model, Ks.image_filename.to_numpy(), Ks[["x", "y"]].to_numpy(np.float64), np.arange(len(Ks)), views, dev, bs, desc)
    Zp = (Zr.astype(np.float32) - pmu) @ pW.T                                 # PCA của lúc train
    M, NCs, R, _ = feats(D, Ks, E["sl"][idx], Be, S, False, True, Zp, True, "cellpose")   # cùng thống kê chuẩn hoá lúc train
    R = add_v5(R, Be); C = np.stack([ptb_logit_np(Be), E["ldet"][idx]], 1) / 4
    M, R = apply_ablate(M, R, ablate, dz)                                         # T169: tắt nhánh (nếu có)
    L = run_model(head, np.zeros((len(Ks), dz), np.float32), M, NCs, C, R, Be, lp, np.arange(len(Ks)), dev)
    return cls_mix(L, Be), Be


# Hợp nhất với điểm Co-DETR rồi tạo dòng nộp.
def fused_rows(E, idx, Q, w):
    """Hợp nhất T160 cho các nút idx (Q đã xếp theo idx) → bảng dòng nộp."""
    from t51_submit import make_rows
    P = Q[:, :N_CLS] / np.clip(Q[:, :N_CLS].sum(1, keepdims=True), 1e-8, None); lq = np.log(P + 1e-8)
    lq = lq - np.log(np.exp(lq).sum(1, keepdims=True)); lq = lq - lq.mean(1, keepdims=True)   # = norm_logp − TB lớp (như t160_fuse)
    L = E["Ls"][idx] + w * lq
    return make_rows(E["K"].iloc[idx].reset_index(drop=True).assign(det_score=1.0), 1 / (1 + np.exp(-L)), 8, 1.0, 100, 0.0, 8)


# Tính mAP trên val.
def val_map(E, Qv, w):
    """mAP chính thức trên val (Qv = Q của các nút val, theo thứ tự np.flatnonzero(E['val']))."""
    from t51_submit import official_map
    if not len(E["gt"]):
        return float("nan")
    r = fused_rows(E, np.flatnonzero(E["val"]), Qv, w)
    return official_map(r[COLS], E["gt"])["map"]


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HUẤN LUYỆN ĐẦU-CUỐI
#   BƯỚC [0] chuẩn bị (một lần mỗi fold): bộ đệm, PCA, đặc trưng hằng số, mốc v5, head thầy mới
#   BƯỚC [1] dựng bộ lấy mẫu, optimizer
#   BƯỚC [2] vòng lặp: a) xuôi qua UNI2-h + head v5  b) đặc trưng sống  c) head thầy  d) 5 loss  e) lan truyền ngược + cập nhật
#   BƯỚC [3] định kỳ đánh giá trên ảnh giữ lại (fold f), lưu checkpoint tốt nhất
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
def train(a, dev):
    # ---- đọc danh sách nút (HÌNH: hộp "Ảnh + nút") ----
    D = root(a)                                                               # thư mục t76/<save>: keepers.csv, t66.npy, nc.npy, morph.npy...
    K = pd.read_csv(D / "keepers.csv")                                        # mọi nút: train trước, rồi val / test
    nt = int((K.split == "train").sum()); Kt = K.iloc[:nt].reset_index(drop=True)   # chỉ lấy nút của ảnh train
    names = Kt.image_filename.to_numpy()                                      # ảnh của từng nút
    XY = Kt[["x", "y"]].to_numpy(np.float64)                                  # toạ độ nút
    Y = Kt.Y.to_numpy()                                                       # nhãn nút (0..7 lớp, 8 = nền)
    fold_img = Kt.fold.to_numpy()                                             # fold (theo slide) của ảnh chứa nút
    if a.limit_images:                                                        # chạy thử (SMOKE): chỉ N ảnh đầu mỗi fold
        keep = set()
        for f in sorted(set(fold_img)):
            keep |= set(sorted(set(names[fold_img == f]))[:a.limit_images])
        U = np.flatnonzero(np.isin(names, list(keep)))
    else:
        U = np.arange(nt)                                                     # U = các nút được dùng
    # điểm detector (det_score) của nút train → logit, dùng làm đầu vào Confidence (HÌNH: "logit det" trong hộp NuClick)
    d_tr = aligned(a.oof, Kt, ["train"])
    det = np.clip(d_tr.det_score.to_numpy(np.float64), 1e-6, 1 - 1e-6)
    ldet = np.log(det / (1 - det)).astype(np.float32)
    # nhãn của Confidence head: c = Dice(mask NuClick tại nút, mask NuClick tại điểm GT) — tính sẵn ở T156 prep
    tg = np.nan_to_num(np.load(D / "nc_tgt.npy")[:nt], nan=0.0).astype(np.float32)
    gid_all = pd.factorize(names)[0]                                          # mã số ảnh (0, 1, 2, ...) của từng nút
    ann = pd.read_csv(ANN_DIR / "train.csv")[["image_filename", "x", "y", "width", "height", "class"]]   # GT để tính mAP
    lp = logprior_t(dev)                                                      # log tần suất lớp (cho khối điều chỉnh β·log prior)
    out_dir = D / a.tag; out_dir.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True); hist = []
    print(f"[T167] {len(U)} / {nt} nút train dùng ({len(set(names[U]))} ảnh) | enc {a.enc} | bước {a.steps} × bs {a.bs} × accum {a.accum} | lr LoRA {a.lr_lora} head v5 {a.lr_v5} head thầy {a.lr_head} | "
          f"λ_c {a.conf_w} λ_s {a.supcon} λ_kl {a.kl} λ_v5 {a.v5_w} | tắt nhánh [{a.ablate or '-'}] | p_nhãn {a.p_lab} cân lớp^{a.bal} | thiết bị {dev} {AMP_DT}", flush=True)

    # --full: MỘT lần chạy trên MỌI ảnh train, khởi tạo từ v5 fold init_fold; theo dõi bằng val (nút Co-DETR, chấm như T160).
    # theo fold: mỗi fold f một lần chạy, khởi tạo từ v5 fold f, chấm trên ảnh fold f giữ lại.
    E = codetr_set(D, K, nt, a.base, a.limit_images) if a.full else None
    runs = [(f"full_i{a.init_fold}", a.init_fold)] if a.full else [(f"fold{f}", f) for f in (a.folds or range(N_FOLDS))]
    for lbl, f in runs:                                                       # lbl = tên checkpoint; f = fold v5 dùng để khởi tạo
        torch.manual_seed(SEED + f); np.random.seed(SEED + f)
        # HÌNH: "UNI2-h + LoRA" và "Head v5" — khởi tạo từ v5 của fold f
        ck = torch.load(WORK / a.enc / f"fold{f}.pt", map_location="cpu", weights_only=False)
        bb, model, views, emeta = build_encoder(ck, dev, train=True)
        if a.full:
            tr, ho = U, U[:0]                                                 # học trên MỌI nút train, không giữ lại gì
            print(f"\n== {lbl}: {len(tr)} nút train ({(Y[tr] != BG).sum()} có nhãn) — TOÀN BỘ ảnh train | theo dõi val: {int(E['val'].sum())} nút Co-DETR, "
                  f"{E['K'].image_filename[E['val']].nunique()} ảnh | views {ck['views']} | bg {model.bg}", flush=True)
        else:
            tr = U[fold_img[U] != f]                                          # nút dùng để HỌC (ảnh không thuộc fold f)
            ho = U[fold_img[U] == f]                                          # nút GIỮ LẠI để chấm điểm (ảnh fold f, model chưa thấy)
            print(f"\n== fold {f}: {len(tr)} nút train ({(Y[tr] != BG).sum()} có nhãn), {len(ho)} nút giữ lại ({(Y[ho] != BG).sum()} có nhãn) | views {ck['views']} | bg {model.bg}", flush=True)

        # ═══ BƯỚC [0]-a — HÌNH: hộp "Bộ đệm mọi nút train" + hộp "PCA 64 chiều ❄" ═══
        # Mã hoá MỌI nút một lần bằng model ban đầu (≈ v5), không gradient. Dùng để:
        #   (1) fit PCA z → 64 chiều (cố định từ đây),  (2) khởi tạo bộ đệm Zc (z_P) và Bc (B) cho "TB ảnh",
        #   (3) giữ một bản B0 = ý kiến v5 BAN ĐẦU làm "thầy" cho phạt KL,  (4) tính mốc mAP của v5.
        # Lưu ra file cache_f{f}.npz → chạy lại không phải mã hoá lại (~10–20 phút).
        cpath = out_dir / f"cache_f{f}{'_lim%d' % a.limit_images if a.limit_images else ''}.npz"
        if cpath.exists():
            c = np.load(cpath); Zc, Bc, pmu, pW = c["Zp"], c["B"], c["mu"], c["W"]; print(f"   bộ đệm: đọc {cpath.name}", flush=True)
        else:
            Zr, Bu = encode(model, names, XY, U, views, dev, a.eval_bs, f"bộ đệm fold {f}")
            from sklearn.decomposition import PCA
            si = np.sort(np.random.default_rng(SEED).choice(len(U), min(40000, len(U)), replace=False))    # fit PCA trên ≤ 40k nút
            pca = PCA(a.pca, svd_solver="randomized", random_state=SEED).fit(Zr[si].astype(np.float32))
            pmu, pW = pca.mean_.astype(np.float32), pca.components_.astype(np.float32)                    # z_P = (z − pmu) @ pW.T
            Zc = np.zeros((nt, a.pca), np.float32); Bc = np.zeros((nt, N_CLS + 1), np.float32)
            for i in range(0, len(U), 20000):
                Zc[U[i:i + 20000]] = (Zr[i:i + 20000].astype(np.float32) - pmu) @ pW.T
            Bc[U] = Bu; del Zr
            np.savez(cpath, Zp=Zc, B=Bc, mu=pmu, W=pW); print(f"   PCA {a.pca} chiều giữ {pca.explained_variance_ratio_.sum():.1%} phương sai -> {cpath.name}", flush=True)
        B0 = Bc.copy()                                                        # ý kiến v5 BAN ĐẦU — "thầy" của phạt KL, không bao giờ đổi

        # ═══ BƯỚC [0]-b — HÌNH: 3 hộp cam "Đặc trưng hằng số ❄" ═══
        # Dùng lại feats() của T156 (cấu hình mrel_r_vk: m_rel = True, img_ctx = True). Trả về:
        #   Mu  (154) = Tier66 + NuClick SO TRONG ẢNH (độ lệch so với trung vị ảnh, hạng %) → nhánh M (qua cổng Confidence)
        #   NCu (11)  = 11 số hình thái NuClick đã chuẩn hoá                           → đầu vào Confidence head
        #   Ru  (78)  = [z_P − TB ảnh (64) | log p − TB ảnh (9) | A (5)] đã chuẩn hoá  → ta chỉ GIỮ A (5 cột cuối) làm hằng số;
        #               64 + 9 cột đầu sẽ được tính LẠI 'sống' trong vòng lặp (có gradient).
        #   S         = thống kê chuẩn hoá (median / IQR) — dùng lại cho phần 'sống' để cùng thang đo.
        Mu, NCu, Ru, S = feats(D, Kt.iloc[U].reset_index(drop=True), U, Bc[U], None, False, True, Zc[U], True, "cellpose")
        dz = a.pca
        M = np.zeros((nt, Mu.shape[1]), np.float32); NCs = np.zeros((nt, 11), np.float32); A = np.zeros((nt, 5), np.float32)
        M[U], NCs[U], A[U] = Mu, NCu, Ru[:, dz + 9:dz + 14]
        med_t = torch.as_tensor(S["r"][0][:dz + 9], dtype=torch.float32, device=dev)    # median của 73 cột 'so trong ảnh'
        iqr_t = torch.as_tensor(S["r"][1][:dz + 9], dtype=torch.float32, device=dev)    # IQR của 73 cột 'so trong ảnh'
        pmu_t, pW_t = torch.as_tensor(pmu, device=dev), torch.as_tensor(pW, device=dev)   # PCA trên GPU (cố định, nhưng gradient đi QUA được)

        # ═══ BƯỚC [0]-c — HÌNH: khung tím "Head của thầy (AdvisorHead)" ═══
        # Dùng lại NGUYÊN class AdvisorHead của T156 (Confidence head, cổng g, nhánh M, nhánh R, hợp nhất, Δ, khối T / β / b, proj SupCon).
        #   dz = 64 (nhánh z tuyệt đối — bị TẮT: luôn đưa vào số 0, như cấu hình mrel_r_vk 'branches mr')
        #   dm = 154 (M), dc = 2 (logit p_tb, logit det), dr = 73 + 5 + 17 = 95 (nhánh R)
        hmeta = dict(dz=dz, dm=M.shape[1], dc=2, dr=dz + 9 + 5 + 2 * N_CLS + 1, d=a.d, fuse="concat", drop=a.drop, clip=a.clip)
        head = AdvisorHead(**hmeta).to(dev)                                   # lớp ra Δ khởi tạo = 0 → bước 0 ≡ v5
        groups = pd.Series(gid_all).groupby(gid_all).indices                 # mã ảnh -> vị trí các nút (cho img_means)

        def to_np_std(X):
            """Chuẩn hoá 73 cột 'so trong ảnh' bằng median / IQR của train, cắt ±5 (bản numpy cho đánh giá)."""
            return np.clip(np.nan_to_num((X - S["r"][0][:dz + 9]) / S["r"][1][:dz + 9]), -5, 5).astype(np.float32)

        # ═══ BƯỚC [3] (định nghĩa trước, gọi trong vòng lặp) — đánh giá ═══
        # Giống hệt khi dự đoán thật: mã hoá lại MỌI nút cần chấm bằng model HIỆN TẠI (không gradient),
        # tính "TB ảnh" CHÍNH XÁC (không dùng bộ đệm), chạy head thầy.
        #   theo fold: mAP 'chỉ lớp' trên ảnh giữ lại (head đổi p(c | tb), p_tb giữ của head v5).
        #   --full   : mAP val sau hợp nhất T160 với Co-DETR (w = a.w) — đúng con số của bản 0.22071 (val .2500).
        def evaluate(step):
            if a.full:
                Qv, Bv = head_q(model, views, head, dz, pmu, pW, S, E, np.flatnonzero(E["val"]), D, dev, lp, a.eval_bs, ablate=a.ablate)
                return val_map(E, Qv, a.w), val_map(E, softmax(Bv), a.w), {}  # (cả mô hình, riêng head v5 hiện tại, —)
            from t90_group_tree import image_rel
            Zr, Bh = encode(model, names, XY, ho, views, dev, a.eval_bs)
            Zp = (Zr.astype(np.float32) - pmu) @ pW.T
            R = add_v5(np.concatenate([to_np_std(image_rel(Kh, Bh, Zp)[0]), A[ho]], 1), Bh)   # [so trong ảnh 73 | A 5 | v5_in 17]
            C = np.stack([ptb_logit_np(Bh), ldet[ho]], 1) / 4
            Mh, R = apply_ablate(M[ho], R, a.ablate, dz)                          # T169: tắt nhánh (nếu có)
            L = run_model(head, np.zeros((len(ho), dz), np.float32), Mh, NCs[ho], C, R, Bh, lp, np.arange(len(ho)), dev)
            m = fold_map(dh, cls_mix(L, Bh), gts, a)                          # mAP của CẢ mô hình đầu-cuối
            m5 = fold_map(dh, softmax(Bh), gts, a)                            # mAP nếu chỉ dùng head v5 (sau khi LoRA đã học thêm)
            dg = cls_diag(L, Bh, Y[ho])                                       # acc / F1 trên nút có nhãn
            return m, m5, dg

        # ═══ BƯỚC [0]-d — mốc so sánh ở bước 0 (Δ = 0 → mô hình ≡ v5 fold f) ═══
        if a.full:
            base_map, _, dg0 = evaluate(0)
            print(f"   mốc bước 0 (≡ v5 fold {f}, Δ = 0): val T160 w {a.w:g} = {base_map:.4f} | tham chiếu học rời T160 (v5 5 fold + head thầy 5 fold): val .2500 → LB 0.22071", flush=True)
        else:
            dh = d_tr.iloc[ho].reset_index(drop=True)                         # khung dữ liệu (ảnh, x, y, det) của nút giữ lại
            gts = ann[ann.image_filename.isin(set(names[ho]))]                # GT của ảnh giữ lại
            Kh = Kt.iloc[ho].reset_index(drop=True)
            base_map = fold_map(dh, softmax(B0[ho]), gts, a)                  # mAP chính thức (cách chấm của cuộc thi) với ý kiến v5
            dg0 = cls_diag(B0[ho], B0[ho], Y[ho])                             # acc / F1 của v5 trên nút có nhãn
            print(f"   mốc bước 0 (≡ v5 fold {f}): mAP giữ lại {base_map:.4f} | nút có nhãn: acc {dg0['acc']:.3f} F1 {dg0['f1']:.3f}", flush=True)

        # ═══ BƯỚC [1] — bộ lấy mẫu, DataLoader, optimizer ═══
        # Lấy mẫu: 75 % batch là nút CÓ NHÃN (cân lớp ∝ số_nút^−0.5 để lớp hiếm được thấy nhiều hơn), 25 % là nút nền.
        lab = np.flatnonzero(Y[tr] != BG); cnt = np.bincount(Y[tr][lab], minlength=N_CLS).astype(float)
        w = np.zeros(nt); w[tr] = (1 - a.p_lab) / max((Y[tr] == BG).sum(), 1)
        wl = cnt[Y[tr][lab]] ** (-a.bal); w[tr[lab]] = a.p_lab * wl / wl.sum()
        nsamp = a.steps * a.accum * a.bs                                      # tổng số crop sẽ đi qua mô hình
        dl = torch.utils.data.DataLoader(NodeSet(names, XY, views, a.jitter), batch_size=a.bs, drop_last=True, num_workers=a.workers, worker_init_fn=_seed_worker,
                                         sampler=torch.utils.data.WeightedRandomSampler(torch.as_tensor(w), nsamp, replacement=True, generator=torch.Generator().manual_seed(SEED + f)),
                                         pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
        # MỘT optimizer cho CẢ 3 khối (đây là điểm "đầu-cuối"), mỗi khối một learning rate:
        groups_opt = [dict(params=[p for p in bb.parameters() if p.requires_grad], lr=a.lr_lora, weight_decay=1e-4),                       # [0] LoRA của UNI2-h
                      dict(params=[p for n, p in model.named_parameters() if not n.startswith("bb.") and p.requires_grad], lr=a.lr_v5, weight_decay=1e-4),   # [1] head v5
                      dict(params=list(head.parameters()), lr=a.lr_head, weight_decay=a.wd)]                                                 # [2] head thầy
        opt = torch.optim.AdamW(groups_opt); warm = max(1, int(0.1 * a.steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))   # khởi động 10 % rồi cosine
        scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and AMP_DT == torch.float16)   # chống tràn số khi lan truyền ngược fp16
        Qe = Qy = None                                                        # hàng đợi SupCon (rỗng lúc đầu)
        best, step, t0 = base_map, 0, time.time()                             # chỉ lưu checkpoint khi HƠN v5

        def ckpt(step, m):
            """Checkpoint = TẤT CẢ phần đã học + mọi hằng số cần để dự đoán: LoRA + head v5 + head thầy + PCA + thống kê chuẩn hoá."""
            return dict(lora=lora_state(bb), v5heads=model.head_state(), head=head.state_dict(), head_meta=hmeta, enc_meta=emeta, pca_mu=pmu, pca_W=pW, stats=S,
                        step=step, map=m, base_map=base_map, init_fold=f, full=bool(a.full), ablate=a.ablate, args=vars(a))
        run = dict(tot=0.0, ce=0.0, conf=0.0, sup=0.0, kl=0.0, v5=0.0); nrun = 0   # cộng dồn loss để in log
        cw = torch.ones(N_CLS, device=dev)                                    # trọng số lớp cho CE (= 1, đã cân bằng bằng lấy mẫu)
        # đưa các mảng hằng số lên GPU một lần
        A_t, M_t, NC_t, ldet_t, tg_t, Y_t, B0_t = (torch.as_tensor(np.array(x), device=dev) for x in (A, M, NCs, ldet, tg, Y, B0))   # np.array: bản sao ghi được (tránh cảnh báo)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train(); head.train(); opt.zero_grad(set_to_none=True)

        # ═══ BƯỚC [2] — VÒNG LẶP ĐẦU-CUỐI (mỗi lượt = 1 batch 8 crop; cứ accum = 4 lượt thì cập nhật trọng số 1 lần) ═══
        for it, batch in enumerate(dl, 1):
            xs = [x.to(dev, non_blocking=True) for x in batch[:-1]]           # mỗi góc nhìn một tensor crop
            j = batch[-1].numpy(); jt = torch.as_tensor(j, device=dev)        # chỉ số các nút trong batch

            # --- [2]-a  HÌNH: "Crop" → "UNI2-h + LoRA" → "z" → "Head v5" → "B"   (CÓ gradient) ---
            z, B = fwd(model, xs, dev)
            zP = (z - pmu_t) @ pW_t.t()                                       # HÌNH: "PCA 64 chiều" → z_P (PCA cố định, gradient vẫn đi qua)

            # --- [2]-b  HÌNH: hộp "So trong ảnh (sống, 73)" + "Ý kiến v5" + "logit p_tb" ---
            mz, mL = img_means(Bc, Zc, groups, gid_all[j])                    # TB cả ảnh từ BỘ ĐỆM (mũi tên xám, không gradient)
            X = torch.cat([zP - torch.as_tensor(mz, device=dev),             # z_P − TB ảnh   (64): tế bào này khác tế bào "điển hình" của ảnh ra sao
                           B.clamp(-12, 0) - torch.as_tensor(mL, device=dev)], 1)   # log p − TB ảnh (9): v5 nghĩ về nó khác gì so với cả ảnh
            R = torch.cat([((X - med_t) / iqr_t).clamp(-5, 5),               # chuẩn hoá median / IQR (cùng thang đo T156)
                           A_t[jt],                                           # A (5): hình thái / mật độ nhân CellposeSAM so với ảnh — hằng số
                           v5_in_t(B)], 1)                                    # ý kiến v5 (17) — SỐNG
            C = torch.stack([ptb_logit(B), ldet_t[jt]], 1) / 4                # [logit p_tb (sống), logit det (hằng)]

            # --- [2]-c  HÌNH: khung tím "Head của thầy" ---
            # trả về: adj = logit cuối 9 lớp (sau khối điều chỉnh T, β, b);  chat = Confidence ĉ;  g = độ mở cổng;  e = embedding cho SupCon.
            # Bên trong: logit = B + Δ (B CÓ gradient → loss ở cuối chảy được về head v5 và LoRA).
            Mj, R = apply_ablate(M_t[jt], R, a.ablate, dz)                        # T169: tắt nhánh M / R / A (mặc định không tắt)
            adj, chat, g, e = head(torch.zeros(len(j), dz, device=dev),       # nhánh z tuyệt đối: TẮT (số 0)
                                   Mj, NC_t[jt], C, R, B, lp)

            # --- [2]-d  HÌNH: 5 hộp "Loss" đỏ ---
            y = Y_t[jt]; lb = y != BG                                         # lb: nút nào có nhãn tế bào
            # (1) L_CE: phân loại 8 lớp p(c | tb), chỉ trên nút có nhãn — mục tiêu chính
            l_ce = F.cross_entropy(adj[lb][:, :N_CLS], y[lb], weight=cw) if lb.any() else adj.sum() * 0
            # (2) λ_c · BCE: Confidence head phải đoán đúng "mask NuClick tại nút có trùng nhân thật không" (c = Dice)
            l_conf = F.binary_cross_entropy_with_logits(chat, tg_t[jt])
            # (3) λ_s · SupCon: tế bào cùng lớp → embedding gần nhau (contrastive loss của thầy)
            l_sup = supcon_q(e, y, Qe, Qy) if a.supcon else adj.new_zeros(())
            # (4) λ_kl · KL: phân bố lớp của (B + Δ) không được trôi quá xa ý kiến v5 BAN ĐẦU (B0) → chống học thuộc
            lq = F.log_softmax((B + head._dl)[:, :N_CLS], 1); l0 = F.log_softmax(B0_t[jt][:, :N_CLS], 1)
            l_kl = (l0.exp() * (l0 - lq)).sum(1).mean()
            # (5) λ_v5 · CE 9 lớp trên B: head v5 vẫn phải phân biệt tế bào / nền đúng (giữ p_tb có nghĩa khi LoRA thay đổi)
            l_v5 = F.nll_loss(B, y)
            # HÌNH: hộp "L = tổng 5 số hạng"
            loss = l_ce + a.conf_w * l_conf + a.supcon * l_sup + a.kl * l_kl + a.v5_w * l_v5

            # --- [2]-e  HÌNH: các mũi tên ĐỎ nét đứt — LAN TRUYỀN NGƯỢC ---
            # Một lệnh backward() duy nhất: gradient đi từ loss → head thầy → (B, z_P) → head v5 → LoRA của UNI2-h.
            scaler.scale(loss / a.accum).backward()
            with torch.no_grad():                                             # HÌNH: mũi tên xám "ghi" — cập nhật bộ đệm + hàng đợi SupCon
                Zc[j] = zP.detach().cpu().numpy(); Bc[j] = B.detach().cpu().numpy()
                Qe = e.detach() if Qe is None else torch.cat([Qe, e.detach()])[-a.queue:]
                Qy = y if Qy is None else torch.cat([Qy, y])[-a.queue:]
            for k_, v_ in (("tot", loss), ("ce", l_ce), ("conf", l_conf), ("sup", l_sup), ("kl", l_kl), ("v5", l_v5)):
                run[k_] += float(v_)
            nrun += 1
            if it % a.accum:                                                  # chưa đủ accum batch → cộng dồn gradient, chưa cập nhật
                continue
            scaler.unscale_(opt)
            # độ lớn gradient của từng khối — in ra log. ‖∇ LoRA‖ > 0 CHỨNG MINH gradient đã đi tới backbone.
            gn = [float(torch.norm(torch.stack([p.grad.float().norm() for p in gg["params"] if p.grad is not None]))) if any(p.grad is not None for p in gg["params"]) else 0.0
                  for gg in groups_opt]
            nn.utils.clip_grad_norm_([p for gg in groups_opt for p in gg["params"]], 1.0)   # cắt gradient quá lớn
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1   # CẬP NHẬT cả 3 khối cùng lúc
            if step % a.log_every == 0 or step == 1:
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                print(f"   bước {step}/{a.steps} | loss {run['tot'] / nrun:.3f} (CE {run['ce'] / nrun:.3f} conf {run['conf'] / nrun:.3f} SupCon {run['sup'] / nrun:.3f} KL {run['kl'] / nrun:.3f} v5 {run['v5'] / nrun:.3f}) "
                      f"| ‖∇‖ LoRA {gn[0]:.2e} head v5 {gn[1]:.2e} head thầy {gn[2]:.2e} | T {torch.exp(head.T_log).item():.2f} θ {head.theta.item():.2f} | {(time.time() - t0) / 60:.1f} phút, GPU đỉnh {mem:.1f} GB", flush=True)
                run = {k_: 0.0 for k_ in run}; nrun = 0

            # --- BƯỚC [3] — đánh giá định kỳ, lưu checkpoint nếu tốt hơn ---
            stop = a.max_hours and (time.time() - t0) / 3600 > a.max_hours
            if step % a.eval_every == 0 or step == a.steps or stop:
                m, m5, dg = evaluate(step); star = ""
                hist.append(dict(run=lbl, fold=f, step=step, map_cls=m, map_v5now=m5, map_v5=base_map, **dg))
                if m > best:                                                  # theo fold: lưu bản tốt nhất trên ảnh giữ lại; --full: bản tốt nhất val để THAM KHẢO
                    best, star = m, " *"
                    torch.save(ckpt(step, m), out_dir / (f"{lbl}_bestval.pt" if a.full else f"{lbl}.pt"))
                if a.full:
                    print(f"   [val] bước {step}: val T160 w {a.w:g} = {m:.4f} ({m - base_map:+.4f} so bước 0; học rời T160 .2500) | riêng head v5 hiện tại {m5:.4f} "
                          f"({(time.time() - t0) / 60:.1f} phút){star}", flush=True)
                else:
                    print(f"   [đánh giá] bước {step}: mAP giữ lại 'chỉ lớp' {m:.4f} ({m - base_map:+.4f} so v5 bước 0) | riêng head v5 sau khi học {m5:.4f} ({m5 - base_map:+.4f}) "
                          f"| nút có nhãn: acc {dg['acc']:.3f} ({dg0['acc']:.3f} ban đầu) F1 {dg['f1']:.3f} ({dg0['f1']:.3f}) ({(time.time() - t0) / 60:.1f} phút){star}", flush=True)
                pd.DataFrame(hist).to_csv(RES / f"{a.tag}_history.csv", index=False, float_format="%.4f")
            if step >= a.steps or stop:
                break
        if a.full:                                                            # MODEL DÙNG THẬT = bản CUỐI (số bước cố định, không chọn theo val)
            torch.save(ckpt(step, hist[-1]["map_cls"] if hist else -1.0), out_dir / f"{lbl}.pt")
        elif not (out_dir / f"{lbl}.pt").exists():                           # không bước nào hơn v5 → vẫn lưu bản cuối để predict chạy được
            torch.save(ckpt(step, -1.0), out_dir / f"{lbl}.pt")
        print(f"-> {lbl}: bước 0 {base_map:.4f} -> tốt nhất {best:.4f} ({best - base_map:+.4f}) | {out_dir / f'{lbl}.pt'}"
              + (f" (bản CUỐI, bước {step}: val {hist[-1]['map_cls']:.4f})" if a.full and hist else ""), flush=True)
        del model, bb, head, opt, dl; torch.cuda.empty_cache() if dev.type == "cuda" else None
    print("=== DONE t167 train", flush=True)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# HÌNH: khung dưới cùng "Suy luận (val / test)"
#   Nút val / test = nút Co-DETR top-1. Chạy mô hình đầu-cuối đã học (KHÔNG loss, KHÔNG gradient) → q = p(c | tb)
#   → ghi file pred_<name>_f<f>.csv → t160_fuse.py ghép: s′_c = logit s_c (Co-DETR) + 0.2 · (log q_c − TB) → file nộp.
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
def predict_full(a, dev):
    """--full: model học trên MỌI ảnh train. members = 1 checkpoint (mặc định) hoặc vài bản khởi tạo khác nhau (TB q, như TB fold của bản học rời).
    Ghi: pred_<name>.csv (để t160_fuse.py so / bootstrap) + OUT/<name>_w<w>/results_val.csv, results_final.csv (FILE NỘP KAGGLE)."""
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum())
    E = codetr_set(D, K, nt, a.base, a.limit_images); lp = logprior_t(dev); idx = np.arange(len(E["K"])); vi = np.flatnonzero(E["val"]); Qs = []
    for lbl in (a.members or [f"full_i{a.init_fold}"]):
        ck = torch.load(D / a.tag / f"{lbl}.pt", map_location="cpu", weights_only=False)
        bb, model, views, _ = build_encoder({**ck["enc_meta"], "lora": ck["lora"], "v5heads": ck["v5heads"]}, dev, train=False)
        head = AdvisorHead(**ck["head_meta"]).to(dev); head.load_state_dict(ck["head"])
        Q, Be = head_q(model, views, head, ck["head_meta"]["dz"], ck["pca_mu"], ck["pca_W"], ck["stats"], E, idx, D, dev, lp, a.eval_bs, f"predict {lbl}", ablate=ck.get("ablate", ""))
        Qs.append(Q)
        print(f"   {lbl}: bước {ck['step']} | {len(idx)} nút | val T160 w {a.w:g}: cả mô hình {val_map(E, Q[vi], a.w):.4f}, riêng head v5 {val_map(E, softmax(Be)[vi], a.w):.4f} "
              f"| đổi argmax lớp so head v5 {(Q[:, :N_CLS].argmax(1) != Be[:, :N_CLS].argmax(1)).mean():.1%}", flush=True)
        del model, bb, head; torch.cuda.empty_cache() if dev.type == "cuda" else None
    Q = sum(Qs) / len(Qs); mv = val_map(E, Q[vi], a.w)
    print(f"[{a.name}] {len(Qs)} thành viên | val T160 w {a.w:g} = {mv:.4f}   (học rời T160: .2500 → LB 0.22071)", flush=True)
    od = OUT / f"{a.name}_w{a.w:g}"; od.mkdir(parents=True, exist_ok=True)
    for nm, m in (("results_val.csv", E["val"]), ("results_final.csv", E["fin"])):
        if not m.any():
            print(f"   (không có ảnh cho {nm})", flush=True); continue
        sub = fused_rows(E, np.flatnonzero(m), Q[m], a.w); sub.insert(0, "id", np.arange(len(sub)))
        sub.to_csv(od / nm, index=False); print(f"   -> {od / nm} ({sub.image_filename.nunique()} ảnh, {len(sub)} dòng)", flush=True)
    if not a.limit_images:
        write_pred(D, E["K"], Q, a.base, a.name)
    print("=== DONE t167 predict", flush=True)


def predict(a, dev):
    if a.full:
        return predict_full(a, dev)
    D = root(a); K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum())
    Ke = K.iloc[nt:].copy(); Ke["_row"] = np.arange(nt, len(K))            # _row = số hàng trong keepers (để đọc t66 / nc / morph)
    Ke = Ke.reset_index(drop=True); splits = sorted(Ke.split.unique())       # nút của ảnh val + test
    if a.limit_images:                                                        # chạy thử: chỉ vài ảnh
        Ke = Ke[Ke.image_filename.isin(sorted(Ke.image_filename.unique())[:a.limit_images])].reset_index(drop=True)
    names, XY = Ke.image_filename.to_numpy(), Ke[["x", "y"]].to_numpy(np.float64); lp = logprior_t(dev); Qs = []
    # LƯU Ý: node_id KHÔNG duy nhất trong keepers (nút train lấy từ file OOF, nút val / test từ file Co-DETR → có thể trùng số)
    #        → lấy vị trí theo SỐ HÀNG, không tra theo node_id trên toàn bảng.
    sl = Ke._row.to_numpy()
    for f in (a.folds or range(N_FOLDS)):
        # nạp mô hình đầu-cuối đã học của fold f: UNI2-h + LoRA mới + head v5 mới + head thầy
        ck = torch.load(D / a.tag / f"fold{f}.pt", map_location="cpu", weights_only=False)
        bb, model, views, _ = build_encoder({**ck["enc_meta"], "lora": ck["lora"], "v5heads": ck["v5heads"]}, dev, train=False)
        head = AdvisorHead(**ck["head_meta"]).to(dev); head.load_state_dict(ck["head"]); dz = ck["head_meta"]["dz"]
        # điểm det của Co-DETR tại nút (đầu vào Confidence)
        de = aligned(a.base_fold.format(f=f), Ke, splits); det = np.clip(de.det_score.to_numpy(np.float64), 1e-6, 1 - 1e-6); ldet = np.log(det / (1 - det)).astype(np.float32)
        # xuôi qua UNI2-h + LoRA + head v5 cho MỌI nút → z, B
        Zr, Be = encode(model, names, XY, np.arange(len(Ke)), views, dev, a.eval_bs, f"predict fold {f}")
        Zp = (Zr.astype(np.float32) - ck["pca_mu"]) @ ck["pca_W"].T          # PCA của lúc train
        # đặc trưng hằng số + 'so trong ảnh' (TB ảnh tính chính xác) — cùng thống kê chuẩn hoá lúc train
        M, NCs, R, _ = feats(D, Ke, sl, Be, ck["stats"], False, True, Zp, True, "cellpose")
        R = add_v5(R, Be); C = np.stack([ptb_logit_np(Be), ldet], 1) / 4
        M, R = apply_ablate(M, R, ck.get("ablate", ""), dz)                       # T169: tắt nhánh như lúc train
        # head thầy → logit → q = p(c | tb) (p_tb giữ của head v5)
        L = run_model(head, np.zeros((len(Ke), dz), np.float32), M, NCs, C, R, Be, lp, np.arange(len(Ke)), dev)
        Q = cls_mix(L, Be); Qs.append(Q)
        q5 = softmax(Be); print(f"   fold {f}: bước {ck['step']} (mAP giữ lại {ck['map']:.4f}, v5 {ck['base_map']:.4f}) | {len(Ke)} nút | đổi argmax lớp so v5 mới: "
                                f"{(Q[:, :N_CLS].argmax(1) != q5[:, :N_CLS].argmax(1)).mean():.1%}", flush=True)
        if not a.limit_images:
            write_pred(D, Ke, Q, a.base, f"{a.name}_f{f}")
        del model, bb, head; torch.cuda.empty_cache() if dev.type == "cuda" else None
    if len(Qs) > 1 and not a.limit_images:                                    # nhiều fold → thêm 1 file trung bình các fold
        write_pred(D, Ke, sum(Qs) / len(Qs), a.base, a.name)
    print("=== DONE t167 predict", flush=True)


def write_pred(D, Ke, Pj, base, name):
    """Ghi file dự đoán cùng định dạng t156 (để t160_fuse.py đọc được):
    lấy file v5 gốc pred_<base>.csv, thay cột log p(c | tb) của mọi detection thuộc nhóm của từng nút bằng ý kiến của mô hình đầu-cuối;
    cột plab (p_tb) giữ nguyên của file gốc."""
    full = pd.read_csv(WORK / "stage4" / f"pred_{base}.csv"); by = pd.Series(np.arange(len(Ke)), index=Ke.node_id.to_numpy())
    mem = pd.read_csv(D / "members.csv"); mem = mem[mem.keeper.isin(set(Ke.node_id))]           # detection → nút đại diện
    pos = pd.Series(np.arange(len(full)), index=full.node_id.to_numpy())
    ri = pos[mem.node_id.to_numpy()].to_numpy(); Q = Pj[by[mem.keeper.to_numpy()].to_numpy()]
    P = Q[:, :N_CLS] / np.clip(Q[:, :N_CLS].sum(1, keepdims=True), 1e-8, None); cols = [f"logit_{c}" for c in range(N_CLS)]
    L = full[cols].to_numpy().copy(); L[ri] = np.log(P + 1e-8); full[cols] = L
    dst = WORK / "stage4" / f"pred_{name}.csv"; full.to_csv(dst, index=False, float_format="%.5f"); print(f"   {len(ri)} detection cập nhật -> {dst}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════════════════════════════
# THAM SỐ DÒNG LỆNH
# ══════════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("train", "predict"):
        s = sub.add_parser(nm); s.add_argument("--save", default="ms_bgT1", help="thư mục nút t76 (keepers, t66, nc, morph)"); s.add_argument("--folds", type=int, nargs="*", default=[])
        s.add_argument("--tag", default="e2e_mrel_r_vk"); s.add_argument("--device", default="cuda"); s.add_argument("--alpha", type=float, default=1.25)
        s.add_argument("--eval_bs", type=int, default=64); s.add_argument("--limit_images", type=int, default=0, help="chạy thử: chỉ N ảnh đầu mỗi fold (train) / N ảnh (predict)")
        s.add_argument("--full", action="store_true", help="học trên MỌI ảnh train (model dùng thật), theo dõi bằng val chấm như T160")
        s.add_argument("--init_fold", type=int, default=0, help="--full: khởi tạo LoRA + head v5 từ v5 fold này")
        s.add_argument("--base", default="MS_bgT1", help="file dự đoán v5 gốc (det_score Co-DETR của nút val / test, khuôn file pred)")
        s.add_argument("--w", type=float, default=0.2, help="trọng số hợp nhất với Co-DETR (T160: 0.2)")
    t = sub.choices["train"]
    t.add_argument("--enc", default="ms_bgT1", help="checkpoint UNI2-h + LoRA khởi tạo (<WORK>/<enc>/fold{f}.pt), vd ms_v5s cho v5′")
    t.add_argument("--oof", default="MS_bg_oofall", help="file dự đoán OOF cho det_score + khung đánh giá của nút train")
    t.add_argument("--steps", type=int, default=1500, help="số lần cập nhật trọng số"); t.add_argument("--bs", type=int, default=8, help="số crop / batch (có gradient)")
    t.add_argument("--accum", type=int, default=4, help="cộng dồn gradient bao nhiêu batch rồi mới cập nhật (batch hiệu dụng = bs × accum)")
    t.add_argument("--eval_every", type=int, default=300); t.add_argument("--log_every", type=int, default=25); t.add_argument("--workers", type=int, default=6)
    t.add_argument("--max_hours", type=float, default=0.0)
    t.add_argument("--lr_lora", type=float, default=1e-4); t.add_argument("--lr_v5", type=float, default=1e-4); t.add_argument("--lr_head", type=float, default=3e-4); t.add_argument("--wd", type=float, default=5e-2)
    t.add_argument("--pca", type=int, default=64); t.add_argument("--d", type=int, default=256); t.add_argument("--drop", type=float, default=0.3); t.add_argument("--clip", type=float, default=2.0)
    t.add_argument("--conf_w", type=float, default=0.5, help="λ_c — trọng số loss Confidence"); t.add_argument("--supcon", type=float, default=0.1, help="λ_s — trọng số SupCon")
    t.add_argument("--queue", type=int, default=1024, help="độ dài hàng đợi embedding cho SupCon")
    t.add_argument("--kl", type=float, default=1.0, help="λ_kl — phạt KL(v5 ban đầu ‖ head): giữ head không trôi xa v5 (T156h)")
    t.add_argument("--v5_w", type=float, default=0.5, help="λ_v5 — CE 9 lớp trên log p của head v5 (giữ p_tb / ý kiến v5 có nghĩa khi LoRA thay đổi)")
    t.add_argument("--p_lab", type=float, default=0.75, help="tỉ lệ nút CÓ NHÃN trong batch"); t.add_argument("--bal", type=float, default=0.5, help="lấy mẫu nút có nhãn ∝ (số nút của lớp)^−bal")
    t.add_argument("--jitter", type=float, default=0.1)
    t.add_argument("--ablate", default="", help="T169 ablation: tắt nhánh, ghép các chữ m (M hình thái Tier66/NuClick), r (so trong ảnh z/log p), a (A CellposeSAM); vd 'm', 'ra'. Mặc định '' = đầy đủ")
    p = sub.choices["predict"]; p.add_argument("--name", default="E2E_T167"); p.add_argument("--base_fold", default="MS_bgT1_f{f}")
    p.add_argument("--members", nargs="*", default=[], help="--full: tên checkpoint trong <tag>/ (mặc định full_i<init_fold>)")
    a = ap.parse_args(); dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if a.cmd == "train" and set(a.ablate) - set("mra"):
        ap.error(f"--ablate chỉ gồm các chữ m, r, a (nhận: {a.ablate!r})")
    {"train": lambda: train(a, dev), "predict": lambda: predict(a, dev)}[a.cmd]()
