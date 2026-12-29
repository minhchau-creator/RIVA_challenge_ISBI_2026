"""v7 #11 · TEXT ENCODER làm "mỏ neo" cho các lớp (vision encoder UNI2-h + text encoder bổ trợ nhau, KHÔNG voting).
Ý tưởng: mỗi lớp được mô tả bằng văn bản theo Bethesda (nhiều câu / lớp, tiếng Anh vì text encoder y sinh học dùng tiếng Anh). Text encoder (BiomedCLIP, công khai, đóng băng)
biến mô tả thành vector t_c. Học phép chiếu W: z (UNI2-h + LoRA của v5, OOF) -> không gian văn bản; logit_c = s · cos(W z, t_c) + b_c.
Lớp nào mô tả gần nhau (NILM ~ INFL, HSIL ~ SCC) thì các mỏ neo gần nhau -> cấu trúc lớp được "gợi ý" từ y văn, hữu ích nhất cho lớp ít mẫu (ASCUS, ASCH).
MỐC SO SÁNH BẮT BUỘC: head tuyến tính trên CÙNG z, cùng cách học (control). Text chỉ có ích nếu thắng control.
Bước:
  sim   : mã hoá mô tả, in ma trận cosine giữa các lớp (kiểm tra text encoder có phân biệt được các lớp không). Vài phút.
  head  : CV 5 fold theo slide trên nút train có nhãn + val; so AUC từng lớp text-anchored vs control; lưu log p 8 lớp cho MỌI nút -> <WORK>/t76/<save>/t95_text_<enc>.npy
          để t90 dùng như nhóm đặc trưng "T" (cấu hình flat_allRT). Chỉ CPU, ~10 phút.
Chạy:  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -u src/ablation_study/t95_text_anchor.py sim
       python -u src/ablation_study/t95_text_anchor.py head
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import WORK, OUT, CLASSES, N_FOLDS, SEED   # noqa: E402

RES = OUT / "t95_text_anchor"; BG = len(CLASSES)
# Mô tả viết theo tiêu chí Bethesda 2014 (Nayar & Wilbur, The Bethesda System for Reporting Cervical Cytology, 3rd ed., 2015) qua các nguồn thứ cấp:
#   PathologyOutlines: cervixcytologyatypicalsquamouscells, cervixASCH, cervixHSILcytology, cervixcytologyLSIL, cervixcytologybenignfeatures, cervixcytologybethesda
#   CytoJournal (ASC-H spectrum; hyperchromatic crowded groups), LibrePathology (gynecologic cytopathology), AAFP 2003 (Bethesda 2001 overview)
# Con số: nhân tế bào trung gian ~35 µm²; ASC-US ~2.5–3x; ASC-H ~1.5–2.5x; LSIL >3x. Lớp HIẾM (ASCUS, ASCH, ENDO) được mô tả kỹ hơn, kèm chẩn đoán phân biệt.
DESC = {
    "NILM": ["a normal superficial or intermediate squamous cell with a small round nucleus, smooth nuclear membrane, fine evenly distributed chromatin and abundant polygonal cytoplasm",
             "benign mature squamous epithelial cell with a low nuclear to cytoplasmic ratio and a small pyknotic or vesicular nucleus",
             "normal intermediate squamous cell whose nucleus, about 35 square microns, serves as the internal size reference on the slide",
             "negative for intraepithelial lesion or malignancy, unremarkable squamous cell without nuclear atypia"],
    "ENDO": ["exfoliated endometrial cells forming tight three dimensional clusters of small, round, uniform nuclei with scant cytoplasm and indistinct cell borders",
             "crowded ball of small dark endometrial cells, nuclei about the size of an intermediate cell nucleus or smaller, indistinct nucleoli",
             "benign endometrial cell group whose dense center is too dark to resolve, sometimes with a biphasic pattern of glandular cells around stromal cells",
             "endometrial cells with apoptotic nuclear debris and vacuolated cytoplasm, a well known benign mimic of a high grade squamous lesion",
             "unlike a high grade lesion, endometrial cell clusters show no spindling, no whorling and no flattened nuclei at the edge of the group",
             "small uniform glandular cells shed from the endometrium, benign finding reported in women 45 years and older"],
    "INFL": ["reactive squamous cell with inflammatory changes: mild, uniform nuclear enlargement smaller than in atypical squamous cells, slight hyperchromasia and a smooth regular nuclear membrane",
             "inflammatory reactive change in a mature squamous cell with fine chromatin, a visible nucleolus and occasional binucleation",
             "squamous cell with a small perinuclear halo that lacks the thick peripheral cytoplasmic rim of a koilocyte",
             "squamous cell with polychromatic or vacuolated cytoplasm in a background of neutrophils and inflammatory exudate",
             "benign reactive cellular change associated with inflammation, classified as negative for intraepithelial lesion"],
    "ASCUS": ["atypical squamous cell of undetermined significance: a mature superficial or intermediate type squamous cell with abundant cytoplasm",
              "nucleus about 2.5 to 3 times the area of a normal intermediate cell nucleus, or about twice the size of a metaplastic cell nucleus",
              "slight nuclear hyperchromasia with minimal irregularity of chromatin distribution or nuclear outline",
              "changes suggestive of a low grade squamous intraepithelial lesion but qualitatively or quantitatively insufficient for a definitive interpretation",
              "nuclear enlargement greater than in reactive inflammatory change but less than in a koilocyte, without a well formed perinuclear cavity",
              "atypical parakeratosis: small dense orange keratinized cell with a slightly enlarged hyperchromatic nucleus",
              "atypical repair with overlapping cells, loss of polarity and anisonucleosis exceeding usual reactive change",
              "atrophic pattern with slightly enlarged hyperchromatic nuclei in parabasal type cells from a postmenopausal woman",
              "borderline squamous atypia between benign reactive change and low grade lesion, poor interobserver agreement",
              "ASC-US, equivocal nuclear atypia in a mature squamous cell, often seen on an inflammatory background"],
    "LSIL": ["low grade squamous intraepithelial lesion: koilocyte with nuclear enlargement more than three times the area of an intermediate cell nucleus",
             "koilocytic squamous cell with a sharply defined perinuclear cavity and a thick condensed peripheral rim of cytoplasm",
             "mature squamous cell with a hyperchromatic, wrinkled, raisin like irregular nucleus and frequent binucleation or multinucleation",
             "HPV cytopathic effect in a superficial or intermediate cell with abundant mature cytoplasm",
             "mild dysplasia, cervical intraepithelial neoplasia grade 1"],
    "ASCH": ["atypical squamous cell, cannot exclude a high grade squamous intraepithelial lesion: a small immature cell with a high nuclear to cytoplasmic ratio",
             "immature metaplastic or parabasal sized squamous cell whose nucleus is about 1.5 to 2.5 times an intermediate cell nucleus",
             "nucleus with hyperchromasia, irregular contour and coarse chromatin, but atypia not sufficient for a definitive high grade lesion",
             "scant atypical cells occurring singly or in small groups of fewer than ten cells, with dense or lacy scant cytoplasm",
             "atypical immature squamous metaplasia: small cells with high nuclear to cytoplasmic ratio and mild to moderate nuclear atypia",
             "crowded sheet of small atypical cells with loss of polarity in which a high grade lesion cannot be excluded",
             "unlike benign immature metaplasia, the nucleus is darker with an irregular membrane and the cytoplasm is scant",
             "smaller nucleus than atypical squamous cells of undetermined significance but a much higher nuclear to cytoplasmic ratio, resembling a high grade lesion",
             "differential diagnosis includes endometrial cells, isolated endocervical cells, histiocytes, IUD effect, atrophy and repair",
             "ASC-H, equivocal high grade atypia in an immature small squamous cell"],
    "HSIL": ["high grade squamous intraepithelial lesion: small immature parabasal sized cell with scant cytoplasm and very high nuclear to cytoplasmic ratio",
             "marked hyperchromasia with coarse granular chromatin and an irregular nuclear membrane with grooves and indentations",
             "dysplastic cells singly or in syncytial hyperchromatic crowded groups with spindling and flattened nuclei at the edge of the group",
             "immature lacy or dense metaplastic cytoplasm, moderate to severe dysplasia, cervical intraepithelial neoplasia grade 2 or 3",
             "carcinoma in situ, small abnormal cells with nuclei filling most of the cell"],
    "SCC": ["squamous cell carcinoma: marked pleomorphism with bizarre tadpole, spindle or fiber shaped malignant cells",
            "keratinized malignant cell with dense orange cytoplasm and a very dark opaque pyknotic nucleus",
            "non keratinizing carcinoma cells with coarsely clumped irregular chromatin and macronucleoli",
            "tumor diathesis with necrotic granular debris, old blood and inflammatory cells in the background",
            "invasive squamous carcinoma, malignant cells far exceeding high grade dysplasia"],
}

# PROMPT v2 (2026-11-12): sửa 6 lỗi của v1 -> chỉ mô tả cái NHÌN THẤY trong tế bào; câu ngắn; KHÔNG phủ định, KHÔNG con số, KHÔNG viết tắt,
# KHÔNG nhắc tên lớp khác, KHÔNG nhân khẩu học. Mỗi lớp đủ 6 trục: nhân (cỡ, màu, chất nhiễm sắc, màng) · tỉ lệ N/C · màu bào tương (nhuộm Pap:
# xanh lục lam = cyanophilic, hồng/cam = eosinophilic/orangeophilic) · so với tế bào xung quanh · sắp xếp (đứng lẻ / mảng / cụm) · ngữ cảnh nhìn thấy.
DESC_V2 = {
    "NILM": ["superficial squamous cell with a tiny dark pyknotic nucleus and abundant pink orange cytoplasm",
             "intermediate squamous cell with a small round vesicular nucleus and abundant blue green cytoplasm",
             "large flat polygonal squamous cell with a very low nuclear to cytoplasmic ratio",
             "small round nucleus with a smooth membrane and fine pale evenly spread chromatin",
             "nucleus the same size and color as most neighboring squamous cells on the slide",
             "single flat cells or loose flat sheets with sharp straight cell borders",
             "a Pap smear image of a normal squamous cell"],
    "ENDO": ["tight three dimensional ball of small uniform cells with overlapping nuclei",
             "small round dark nuclei of equal size packed closely together",
             "scant pale vacuolated cytoplasm and indistinct cell borders",
             "dense dark cluster center with small round cells at the edges",
             "cells much smaller than surrounding squamous cells, grouped in a compact cluster",
             "tiny dark nuclear fragments and debris inside the cell cluster",
             "a Pap smear image of endometrial cells"],
    "INFL": ["mature squamous cell with a slightly enlarged round nucleus and a smooth nuclear membrane",
             "nucleus slightly larger and paler than neighboring squamous cells, fine chromatin and a small visible nucleolus",
             "squamous cell with a small clear perinuclear halo and pink or multicolored cytoplasm",
             "cytoplasm with small vacuoles and fuzzy moth eaten edges",
             "squamous cell partly covered by many small neutrophils",
             "two small uniform nuclei within one squamous cell",
             "low nuclear to cytoplasmic ratio with abundant cytoplasm",
             "a Pap smear image of a reactive inflamed squamous cell"],
    "ASCUS": ["mature squamous cell with abundant blue green or pink cytoplasm and an enlarged nucleus",
              "nucleus clearly larger than the nuclei of surrounding squamous cells",
              "slightly dark nucleus with a slightly irregular outline and slightly uneven chromatin",
              "low to moderate nuclear to cytoplasmic ratio in a large flat cell",
              "faint vague clearing of the cytoplasm around the nucleus",
              "small dense orange keratinized cell with a slightly enlarged dark nucleus",
              "isolated single atypical cell among normal looking squamous cells",
              "a Pap smear image of an atypical mature squamous cell"],
    "LSIL": ["large mature squamous cell with a big dark wrinkled raisin shaped nucleus",
             "nucleus much larger and darker than the nuclei of surrounding squamous cells",
             "sharply outlined clear cavity around the nucleus with a thick dense rim of cytoplasm",
             "two or more enlarged dark nuclei within one large cell",
             "abundant blue green or pink cytoplasm with a moderate nuclear to cytoplasmic ratio",
             "single cells or loose flat sheets of large cells with perinuclear cavities",
             "a Pap smear image of a koilocyte"],
    "ASCH": ["small round immature squamous cell with a high nuclear to cytoplasmic ratio",
             "nucleus fills most of a small cell with scant dense blue green cytoplasm",
             "dark nucleus with a slightly irregular contour and coarse chromatin",
             "cell smaller than surrounding squamous cells but with a relatively large dark nucleus",
             "single isolated small atypical cells or tiny groups of a few cells",
             "small metaplastic cell with dense rounded cytoplasm and an atypical nucleus",
             "a Pap smear image of an atypical immature squamous cell"],
    "HSIL": ["small immature cell with very scant cytoplasm and a very high nuclear to cytoplasmic ratio",
             "very dark nucleus with coarse granular chromatin and an irregular grooved membrane",
             "nucleus occupying almost the entire cell, much darker than neighboring nuclei",
             "crowded dark syncytial group of overlapping cells with elongated spindle shaped nuclei",
             "small round cells with lacy or dense blue green cytoplasm",
             "cells single, in loose sheets or in tightly crowded dark groups",
             "a Pap smear image of high grade dysplastic squamous cells"],
    "SCC": ["bizarre pleomorphic malignant cell with a tadpole, spindle or fiber shape",
            "bright orange keratinized cytoplasm with an ink black opaque nucleus",
            "very large irregular nucleus with coarsely clumped chromatin and a prominent nucleolus",
            "cells varying greatly in size and shape from each other",
            "single malignant cells or disorderly groups with granular necrotic debris and blood",
            "a Pap smear image of squamous cell carcinoma"],
}
PROMPTS = {"v1": DESC, "v2": DESC_V2}



def encode(enc, prompt="v1"):
    """Trả (8, d) vector mô tả đã chuẩn hoá (trung bình các câu của mỗi lớp) + (n_câu, d) từng câu."""
    P = PROMPTS[prompt]; texts = [t for c in CLASSES for t in P[c]]; owner = np.array([k for k, c in enumerate(CLASSES) for _ in P[c]])
    if enc == "fake":                                                      # chỉ để chạy thử code ở local
        E = np.random.default_rng(0).normal(size=(len(texts), 64))
    elif enc == "biomedclip":
        import open_clip
        name = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        model, _ = open_clip.create_model_from_pretrained(name); tok = open_clip.get_tokenizer(name); model.eval()
        with torch.no_grad():
            E = model.encode_text(tok(texts, context_length=256)).float().numpy()
    elif enc == "conch":                                                   # CONCH (MahmoodLab): ảnh–văn bản chuyên MÔ BỆNH HỌC; cần quyền truy cập HF hoặc file checkpoint
        import os
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize
        ck = os.environ.get("CONCH_CKPT", "")
        model, _ = (create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=ck) if ck else
                    create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch", hf_auth_token=os.environ.get("HF_TOKEN")))
        model.eval()
        with torch.no_grad():
            E = model.encode_text(tokenize(texts=texts, tokenizer=get_tokenizer())).float().numpy()
    else:                                                                  # câu-embedding y sinh (sentence-transformers)
        from sentence_transformers import SentenceTransformer
        E = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO").encode(texts)
    E = E / np.linalg.norm(E, axis=1, keepdims=True); T = np.stack([E[owner == k].mean(0) for k in range(BG)]); T = T / np.linalg.norm(T, axis=1, keepdims=True)
    return T.astype(np.float32), E.astype(np.float32), owner


def tag(a):
    return a.enc if a.prompt == "v1" else f"{a.enc}_{a.prompt}"


def sim(a):
    T, E, owner = encode(a.enc, a.prompt); C = T @ T.T; pd.set_option("display.width", 200)
    print(f"Cosine giữa mô tả các lớp ({a.enc}). Có cấu trúc khi: NILM~INFL, ASCUS~LSIL, HSIL~SCC~ASCH cao hơn các cặp xa.\n" + pd.DataFrame(C, CLASSES, CLASSES).round(3).to_string())
    S = E @ E.T; same = owner[:, None] == owner[None]; iu = np.triu_indices(len(E), 1)
    w_in, w_out = S[iu][same[iu]].mean(), S[iu][~same[iu]].mean(); off = C[~np.eye(BG, dtype=bool)]
    print(f"\nSO SÁNH CÔNG BẰNG (từng câu): giống TRONG lớp {w_in:.3f} | GIỮA các lớp {w_out:.3f} | chênh {w_in - w_out:+.3f}")
    print(f"Mỏ neo (trung bình lớp): cosine giữa các lớp trung bình {off.mean():.3f}, khoảng {off.min():.3f}–{off.max():.3f} (BiomedCLIP: .898, .817–.956)")
    nn_ok = np.mean([owner[np.argsort(-S[i])[1]] == owner[i] for i in range(len(E))])
    print(f"Câu gần nhất của mỗi câu thuộc CÙNG lớp: {nn_ok:.0%} (ngẫu nhiên ~{1 / BG:.0%}). Đọc: chênh > 0.05 và tỉ lệ này cao -> text encoder tách được các lớp, đáng chạy tiếp.")
    np.save(RES / f"text_{tag(a)}.npy", T); np.savez(RES / f"text_{tag(a)}_all.npz", E=E, owner=owner)


class Anchor(nn.Module):
    """text=True: logit_c = s · gộp_k cos(W z, e_{c,k}) + b_c; gộp = trung bình mỏ neo (mean) hoặc logsumexp mềm theo từng câu (lse: lớp hiếm có nhiều kiểu hình,
    ví dụ ASCUS gồm cả atypical parakeratosis, atypical repair, atrophy). text=False: head tuyến tính control."""

    def __init__(self, dim, T, E, owner, text, proto):
        super().__init__()
        self.text, self.proto = text, proto
        if text:
            self.register_buffer("T0", torch.from_numpy(T)); self.register_buffer("E0", torch.from_numpy(E)); self.register_buffer("own", torch.from_numpy(owner).long())
            self.T, self.E = nn.Parameter(torch.from_numpy(T).clone()), nn.Parameter(torch.from_numpy(E).clone())   # chỉ được cập nhật khi --learn_anchor > 0
            self.W = nn.Linear(dim, T.shape[1], bias=False); self.s = nn.Parameter(torch.tensor(10.0))
        else:
            self.W = nn.Linear(dim, BG, bias=False)
        self.b = nn.Parameter(torch.zeros(BG))

    def anchor_penalty(self):
        return ((self.T - self.T0) ** 2).sum() + ((self.E - self.E0) ** 2).sum()

    def forward(self, x):
        if not self.text:
            return self.W(x) + self.b
        v = F.normalize(self.W(x), dim=1)
        if self.proto == "mean":
            return self.s * v @ F.normalize(self.T, dim=1).t() + self.b
        S = self.s * v @ F.normalize(self.E, dim=1).t(); out = torch.full((len(x), BG), -1e4, device=x.device)
        for k in range(BG):
            m = self.own == k; out[:, k] = torch.logsumexp(S[:, m], 1) - np.log(int(m.sum()))
        return out + self.b


def train_head(X, y, TE, text, a):
    T, E, owner = TE; torch.manual_seed(SEED); m = Anchor(X.shape[1], T, E, owner, text, a.proto)
    if text and not a.learn_anchor:
        m.T.requires_grad_(False); m.E.requires_grad_(False)                     # mỏ neo CỐ ĐỊNH (như lần chạy trước)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=a.wd)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y); n = len(X); c = np.bincount(y, minlength=BG).astype(float)
    cw = torch.tensor((c.sum() / np.maximum(c, 1)) ** a.cw_pow, dtype=torch.float32); cw = cw / cw[c > 0].mean()      # nâng lớp hiếm, áp NHƯ NHAU cho control
    for _ in range(a.epochs):
        for idx in torch.randperm(n).split(a.bs):
            loss = F.cross_entropy(m(Xt[idx]), yt[idx], weight=cw)
            if text and a.learn_anchor:
                loss = loss + a.learn_anchor * m.anchor_penalty()                   # mỏ neo học được nhưng bị kéo về văn bản
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return lambda Z: torch.log_softmax(m(torch.from_numpy(Z)), 1).detach().numpy()


def per_class_auc(y, L):
    return {c: (roc_auc_score(y == k, L[:, k]) if (y == k).any() and (y != k).any() else np.nan) for k, c in enumerate(CLASSES)}


def per_class_ap(y, L):
    from sklearn.metrics import average_precision_score
    return {c: (average_precision_score(y == k, L[:, k]) if (y == k).any() else np.nan) for k, c in enumerate(CLASSES)}


def head(a):
    D = WORK / "t76" / a.save; K = pd.read_csv(D / "keepers.csv"); nt = int((K.split == "train").sum()); Kt, Ke = K.iloc[:nt], K.iloc[nt:]
    if a.enc == "fake":
        TE = encode("fake")
    else:
        z = np.load(RES / f"text_{tag(a)}_all.npz"); TE = (np.load(RES / f"text_{tag(a)}.npy"), z["E"], z["owner"])
    Zt = np.asarray(np.load(D / "z_train.npy", mmap_mode="r"), dtype=np.float32); mu, sd = Zt.mean(0), Zt.std(0) + 1e-6; Zt = (Zt - mu) / sd
    Yt, fold = Kt.Y.to_numpy(), Kt.fold.to_numpy(); lab = Yt < BG; vm = (Ke.split == "val").to_numpy(); Ye = Ke.Y.to_numpy()
    out = {}; rows = []
    for hn, text in (("control", False), ("text", True)):
        Lt = np.zeros((nt, BG), np.float32)
        for g in range(N_FOLDS):
            tr = lab & (fold != g); f = train_head(Zt[tr], Yt[tr], TE, text, a); Lt[fold == g] = f(Zt[fold == g])
        f = train_head(Zt[lab], Yt[lab], TE, text, a)
        Le = np.mean([f((np.asarray(np.load(D / f"z_eval_f{k}.npy", mmap_mode="r"), dtype=np.float32) - mu) / sd) for k in range(N_FOLDS)], 0)
        out[hn] = np.concatenate([Lt, Le]); ve = vm & (Ye < BG)
        cv, va, cva, vaa = per_class_auc(Yt[lab], Lt[lab]), per_class_auc(Ye[ve], Le[ve]), per_class_ap(Yt[lab], Lt[lab]), per_class_ap(Ye[ve], Le[ve])
        for c in CLASSES:
            rows.append(dict(head=hn, lop=c, auc_cv=cv[c], auc_val=va[c], ap_cv=cva[c], ap_val=vaa[c]))
        print(f"   xong {hn}: macro AUC CV {np.nanmean(list(cv.values())):.4f} | val {np.nanmean(list(va.values())):.4f}", flush=True)
    R = pd.DataFrame(rows).pivot(index="lop", columns="head").reindex(CLASSES)
    for m_ in ("auc_cv", "auc_val", "ap_cv", "ap_val"):
        R[("Δ text−control", m_)] = R[(m_, "text")] - R[(m_, "control")]
    pd.set_option("display.width", 250); print(f"\nMột-lớp-so-với-còn-lại trên nút có nhãn, text-anchored ({a.proto}) vs control tuyến tính trên CÙNG z, cw_pow {a.cw_pow}. Lớp HIẾM cần xem: ASCUS, ASCH, ENDO.\n" + R.round(4).to_string())
    R.to_csv(RES / f"head_{a.enc}.csv", float_format="%.4f")
    nm = tag(a) + ("_learn" if a.learn_anchor else ""); np.save(D / f"t95_text_{nm}.npy", out["text"]); np.save(D / f"t95_ctrl_{nm}.npy", out["control"])
    print(f"-> {D}/t95_text_{nm}.npy, t95_ctrl_{nm}.npy (dùng làm nhóm T trong t90: --text_enc {nm})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sim", "head"]); ap.add_argument("--enc", default="biomedclip", choices=["biomedclip", "conch", "pubmedbert", "fake"])
    ap.add_argument("--save", default="ms_bg"); ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--proto", default="lse", choices=["mean", "lse"], help="gộp các câu mô tả: mean = 1 mỏ neo/lớp; lse = theo câu gần nhất (lớp hiếm nhiều kiểu hình)")
    ap.add_argument("--prompt", default="v1", choices=list(PROMPTS), help="v1 = mô tả kiểu sách (lần trước); v2 = chỉ cái nhìn thấy, câu ngắn, có màu nhuộm / N:C / so với xung quanh / sắp xếp")
    ap.add_argument("--learn_anchor", type=float, default=0.0, help="> 0: mỏ neo khởi tạo từ text rồi HỌC TIẾP, phạt L2 với hệ số này; 0 = cố định")
    ap.add_argument("--cw_pow", type=float, default=0.5, help="trọng số lớp (nâng lớp hiếm), áp như nhau cho text và control")
    a = ap.parse_args(); RES.mkdir(parents=True, exist_ok=True); {"sim": sim, "head": head}[a.cmd](a)
