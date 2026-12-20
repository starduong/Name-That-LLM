"""Sinh 4 notebook trong notebooks/ (chạy: python scripts/make_notebooks.py).
Notebook chỉ gọi hàm trong src/ và vẽ hình; logic nằm trong src/."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import sys, os, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown, Image
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 120)
sns.set_theme(style='whitegrid', font_scale=0.9)
from src.config import FIGURES, REPORTS, ARTIFACTS
from src.labels import LABELS, FAMILY_MAP, FAMILY_MODELS
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES / f'{name}.png', dpi=130); plt.show()"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "ntl", "display_name": "Python (name-that-llm)", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


# Bản clone từ GitHub không có artifacts/models (mô hình nằm ở output Kaggle): khi đó notebook 03/04 chỉ đọc và
# hiển thị kết quả đã lưu trong artifacts/ + reports/, không tính lại (tránh ghi đè bằng kết quả thiếu mô hình GPU).
USE_SAVED_LINE = (
    "USE_SAVED = not any((ARTIFACTS/'models').glob('*'))  "
    "# True: chỉ hiển thị kết quả đã lưu (mô hình ở output Kaggle)\n"
    "print('Chế độ:', 'hiển thị kết quả đã lưu' if USE_SAVED else 'tính lại từ mô hình trong artifacts/models')"
)

M = lambda s: ("md", s)  # noqa: E731
C = lambda s: ("code", s)  # noqa: E731

# =============================================================================== 01
nb01 = [
    M(
        "# 01 — Xây dựng bộ dữ liệu\n\nLogic nằm trong `src/data/`. Notebook này chạy pipeline (bước 1–9) "
        "rồi trình bày kết quả. Đặt `REBUILD = True` để chạy lại toàn bộ (~6–10 phút trên CPU)."
    ),
    C(SETUP),
    C(
        "REBUILD = False\nfrom src.data.loaders import download_all\ndisplay(download_all())\n"
        "if REBUILD or not (ROOT/'data/processed/all.parquet').exists():\n"
        "    from src.data.build import build\n    info = build()"
    ),
    C(
        "allp = pd.read_parquet('data/processed/all.parquet', columns=['uid','model','source','n_words','keep','drop_reason','prompt_id','split','pool_rank','is_proxy'])\n"
        "off = pd.read_parquet('data/processed/official.parquet')\n"
        "print('official_proxy' if off.is_proxy.any() else 'official thật', len(off), 'đoạn,', off.prompt_id.nunique(), 'prompt')\n"
        "display(Markdown(open('reports/data_card.md', encoding='utf-8').read()))"
    ),
    M("## Phân bố độ dài theo nguồn"),
    C(
        "k = allp[allp.keep]\nfig, ax = plt.subplots(figsize=(8,4))\n"
        "sns.histplot(data=k, x='n_words', hue='source', stat='density', common_norm=False, element='step', bins=42, ax=ax)\n"
        "ax.set_title('Phân bố số từ theo nguồn (sau lọc)'); savefig('data_length_by_source')"
    ),
    M("## Kiểm tra các tập chia\n\nKhông có prompt nào vừa ở test vừa ở dev; các fold không chia sẻ prompt."),
    C(
        "folds = pd.read_csv('data/splits/folds.csv'); test_prompts = open('data/splits/test_prompts.txt').read().split()\n"
        "dev = folds[folds.fold>=0]\nassert not set(dev.prompt_id) & set(test_prompts)\n"
        "assert dev.groupby('prompt_id').fold.nunique().max() == 1\n"
        "display(dev.groupby('fold').agg(n=('uid','size'), prompts=('prompt_id','nunique')))\n"
        "display(pd.crosstab(dev.model, dev.fold).head(18))\n"
        "print('Test-Official:', (folds.fold==-1).sum(), 'đoạn /', len(test_prompts), 'prompt')\n"
        "display(allp[allp.source!='official'].split.value_counts())"
    ),
]

# =============================================================================== 02
nb02 = [
    M(
        "# 02 — EDA chuyên sâu\n\nMỗi phần mở đầu bằng **một câu hỏi** và kết thúc bằng **một kết luận dẫn sang việc train**. "
        "EDA chỉ dùng phần **dev** của official (không nhìn Test-Official) và một mẫu pool."
    ),
    C(
        SETUP
        + "\nfrom src.eda import analysis as A\nfrom src.features.stylometry import stylometric_features, FEATURE_GROUPS\n"
        "from src.utils.io import load_dev_test_ood_pool\n"
        "dev, test, ood, pool = load_dev_test_ood_pool(); del test\n"
        "ps = pool.sample(frac=1, random_state=42).groupby(['model','source']).head(300).reset_index(drop=True)\n"
        "print(len(dev), 'đoạn dev;', len(ps), 'đoạn pool mẫu;', len(pool), 'đoạn pool train')\nFINDINGS = []"
    ),
    # ---------- A
    M("## Phần A. Tổng quan dữ liệu\n\n**Câu hỏi:** lớp nào thiếu dữ liệu, nguồn nào lệch về độ dài?"),
    C(
        "cnt = A.counts_model_source(dev, pool)\nfig, ax = plt.subplots(figsize=(7,7))\n"
        "sns.heatmap(cnt, annot=True, fmt=',', cmap='Blues', norm=plt.matplotlib.colors.LogNorm(), annot_kws={'size':7}, ax=ax)\n"
        "ax.set_title('Số đoạn theo mô hình × nguồn (dev + pool train)'); savefig('eda_A_counts')"
    ),
    C(
        "d = pd.concat([dev.assign(src='official'), ps.assign(src='pool')])\nfig, ax = plt.subplots(figsize=(12,4.5))\n"
        "sns.violinplot(data=d, x='model', y='n_words', hue='src', split=True, inner='quart', order=LABELS, ax=ax, cut=0, linewidth=0.6)\n"
        "ax.tick_params(axis='x', rotation=70); ax.set_title('Số từ theo mô hình: official vs pool'); savefig('eda_A_length_violin')\n"
        "display(A.prompt_stats(pd.concat([dev, pool])))"
    ),
    C(
        "lens = d.groupby(['model','src']).n_words.median().unstack()\nlens['chênh'] = lens.pool - lens.official\n"
        "few = cnt.drop(columns=[c for c in cnt.columns if c=='official']).sum(1).nsmallest(3)\n"
        "msg = (f\"**Kết luận A:** lớp ít dữ liệu pool nhất: {', '.join(f'{k} ({v:,})' for k,v in few.items())}. \"\n"
        '       f"Độ dài trung vị official {dev.n_words.median():.0f} từ, pool {ps.n_words.median():.0f} từ; mô hình lệch độ dài nhiều nhất giữa hai nguồn: "\n'
        "       f\"{lens['chênh'].abs().idxmax()} ({lens.loc[lens['chênh'].abs().idxmax(),'chênh']:+.0f} từ). → Giữ cân bằng lớp bằng `class_weight='balanced'` và giới hạn pool mỗi lớp.\")\n"
        "display(Markdown(msg)); FINDINGS.append(('Pool thiếu nhất ở ' + few.index[0], 'Cân bằng lớp, N_MAX mỗi lớp, class_weight'))"
    ),
    # ---------- B
    M(
        "## Phần B. Độ lệch giữa các nguồn\n\n**Câu hỏi:** pool có cùng phân phối với official không? Nên đặt `sample_weight` cho pool bao nhiêu?"
    ),
    C(
        "av = A.adversarial_validation(dev.text, ps.sample(len(dev)*2, random_state=42).text)\n"
        "print(f\"Adversarial validation AUC (official vs pool) = {av['auc']:.3f}\")\n"
        "print('n-gram đặc trưng official:', av['top_official'][:15]); print('n-gram đặc trưng pool:', av['top_pool'][:15])\n"
        "per_src = {s: A.adversarial_validation(dev.text, ps[ps.source==s].text)['auc'] for s in ps.source.unique()}\nprint('AUC theo nguồn:', {k: round(v,3) for k,v in per_src.items()})"
    ),
    C(
        "st_dev = stylometric_features(dev.text); st_ps = stylometric_features(ps.text)\n"
        "feats = ['em_dash','curly_double','curly_single','semicolon','colon','sent_len_mean','word_len_mean','mattr','log_n_words','comma']\n"
        "ks = A.ks_by_model(st_dev, st_ps, dev.model, ps.model, feats)\n"
        "piv = ks.pivot(index='model', columns='feature', values='ks').reindex(LABELS)\nfig, ax = plt.subplots(figsize=(9,6))\n"
        "sns.heatmap(piv, annot=True, fmt='.2f', cmap='Reds', vmin=0, vmax=0.6, annot_kws={'size':7}, ax=ax)\n"
        "ax.set_title('KS statistic official vs pool, theo mô hình (cao = lệch)'); savefig('eda_B_ks')\n"
        "print('Tỉ lệ cặp (mô hình, đặc trưng) lệch có ý nghĩa (p<0.01):', round((ks.p<0.01).mean(),3))"
    ),
    C(
        "samp = A.reading_samples(pd.concat([dev.assign(source='official'), ps]), n=5)\n"
        "with open('reports/eda_reading_samples.md','w',encoding='utf-8') as f:\n"
        "    for (m,s),g in samp.groupby(['model','source']):\n"
        "        f.write(f'## {m} — {s}\\n\\n' + '\\n\\n'.join('> '+t.replace(chr(10),' ') for t in g.text) + '\\n\\n')\n"
        "for m in ['claude-opus-5','gemini-3.8-flash','gpt-5.6-sol']:\n"
        "    for s in ['official','open_pool']:\n"
        "        t = samp[(samp.model==m)&(samp.source==s)].text.iloc[0]; print(f'--- {m} [{s}]:', t[:400], '\\n')"
    ),
    C(
        "auc = av['auc']\nw = 1.0 if auc < 0.65 else (0.5 if auc < 0.8 else 0.33)\n"
        "msg = (f\"**Kết luận B:** AUC = {auc:.3f} → \" + ('pool gần như cùng phân phối' if auc<0.65 else 'pool lệch vừa' if auc<0.8 else 'pool lệch mạnh') +\n"
        '       f". Đề xuất trọng số official : pool = 3 : 1 (pool_weight tương đối ≈ {w:.2f} so với official khi tính cả số lượng); "\n'
        '       f"{(ks.p<0.01).mean():.0%} cặp (mô hình, đặc trưng) lệch có ý nghĩa → nên thử thêm lọc theo độ giống văn phong (E4).")\n'
        "display(Markdown(msg)); FINDINGS.append((f'Pool lệch so với official (AUC = {auc:.2f})', 'sample_weight official=3, pool=1; so sánh pool lọc/không lọc (E4)'))"
    ),
    # ---------- C
    M(
        "## Phần C. Dấu vân tay văn phong\n\n**Câu hỏi:** mỗi mô hình/hãng có dấu vân tay văn phong đo được không? Đặc trưng nào tách hãng, đặc trưng nào tách anh em?"
    ),
    C(
        "allst = pd.concat([st_dev, st_ps], ignore_index=True); ally = np.r_[dev.model, ps.model]\n"
        "z = A.zscore_cols(A.style_by_model(allst, ally))\nordered = [f for g in FEATURE_GROUPS.values() for f in g if f in z.columns]\n"
        "fig, ax = plt.subplots(figsize=(15,6.5))\nsns.heatmap(z[ordered].clip(-3,3), cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label':'z-score'})\n"
        "for p in np.cumsum([len(v) for v in FAMILY_MODELS.values()])[:-1]: ax.axhline(p, color='k', lw=1)\n"
        "ax.set_title('Heatmap mô hình × đặc trưng văn phong (z-score, sắp theo hãng)'); savefig('eda_C_style_heatmap')"
    ),
    C(
        "rate = pd.DataFrame({'có em-dash': allst.has_em_dash.groupby(ally).mean(), 'có nháy cong': allst.has_curly.groupby(ally).mean()}).reindex(LABELS)*100\n"
        "ax = rate.plot.bar(figsize=(12,4)); ax.set_ylabel('% đoạn'); ax.set_title('Tỉ lệ đoạn có em-dash / nháy cong theo mô hình'); savefig('eda_C_dash_quotes')\n"
        "display(rate.round(1).T)"
    ),
    C(
        "mi = A.mutual_info_table(allst, ally)\ndisplay(mi.head(20).round(4))\n"
        "ax = mi.head(20)[['mi_label','mi_family','mi_within_family']].plot.barh(figsize=(8,7)); ax.invert_yaxis(); ax.set_title('Mutual information với nhãn / hãng / nhãn trong hãng'); savefig('eda_C_mutual_info')"
    ),
    C(
        "top_fam = mi.sort_values('mi_family', ascending=False).index[:3].tolist(); top_wf = mi.sort_values('mi_within_family', ascending=False).index[:3].tolist()\n"
        "nod = rate['có em-dash'].nsmallest(3); \n"
        "msg = (f\"**Kết luận C:** đặc trưng tách **hãng** mạnh nhất: {', '.join(top_fam)}; tách **anh em trong hãng**: {', '.join(top_wf)}. \"\n"
        "       f\"Mô hình ít dùng em-dash nhất: {', '.join(f'{k} ({v:.0f}%)' for k,v in nod.items())}. → Không chuẩn hoá Unicode; thêm đặc trưng đếm dấu câu (T1) và char n-gram giữ hoa thường.\")\n"
        "display(Markdown(msg)); FINDINGS.append(('Em-dash và nháy cong tách rõ các hãng (' + ', '.join(top_fam) + ')', 'Không chuẩn hoá Unicode; giữ dấu câu; đặc trưng đếm dấu câu'))"
    ),
    # ---------- D
    M(
        "## Phần D. Từ vựng đặc trưng\n\n**Câu hỏi:** từ/cụm nào đặc trưng cho từng mô hình (sau khi loại từ chủ đề)? Hư từ có tách được mô hình cùng hãng không?"
    ),
    C(
        "lo = A.log_odds_dirichlet(pd.concat([dev.text, ps.text]).tolist(), ally, np.r_[dev.prompt_id, ps.prompt_id], min_prompts=10)\n"
        "top = lo.groupby('model').head(12).groupby('model').term.apply(lambda s: ' · '.join(s)).reindex(LABELS)\n"
        "display(top.to_frame('top terms (weighted log-odds, Dirichlet prior)'))\nlo.to_csv('reports/eda_log_odds.csv', index=False)"
    ),
    C(
        "fw = A.function_word_rates(pd.concat([dev.text, ps.text]).tolist(), ally)\n"
        "dev_fw = fw.sub(fw.groupby(lambda m: FAMILY_MAP[m]).transform('mean'))\n"
        "cols = dev_fw.abs().max().nlargest(25).index\nfig, ax = plt.subplots(figsize=(12,6))\n"
        "sns.heatmap(dev_fw[cols], cmap='RdBu_r', center=0, ax=ax); ax.set_title('Tần suất hư từ (/1000 từ) sau khi trừ trung bình hãng'); savefig('eda_D_function_words')\n"
        "sh = A.function_word_split_half(pd.concat([dev, ps]).reset_index(drop=True), n_rep=10)\ndisplay(sh.round(3))"
    ),
    C(
        "sig = A.signature_phrases(pd.concat([dev.text, ps.text]).tolist(), ally)\nfig, ax = plt.subplots(figsize=(11,6))\n"
        "sns.heatmap(sig, annot=True, fmt='.0f', cmap='Greens', annot_kws={'size':7}, ax=ax); ax.set_title('Cụm từ “đặc sản” (% đoạn chứa)'); savefig('eda_D_signature_phrases')"
    ),
    C(
        "stable = sh['mean'].mean()\nmsg = (f\"**Kết luận D:** chênh lệch hư từ trong nội bộ hãng có tương quan split-half trung bình ρ = {stable:.2f} \"\n"
        "       + ('(ổn định → hư từ mang tín hiệu phân biệt anh em)' if stable > 0.3 else '(yếu → hư từ chỉ giúp một phần)') +\n"
        "       '. → Dùng **cả** n-gram ký tự (bắt dấu câu, hình vị) và n-gram từ; **giữ stop word** (kiểm chứng ở E2).')\n"
        "display(Markdown(msg)); FINDINGS.append((f'Hư từ tách mô hình cùng hãng (split-half ρ={stable:.2f})', 'Giữ stop word; mô hình 2 tầng với đặc trưng hư từ (T7)'))"
    ),
    # ---------- E
    M(
        "## Phần E. Vị trí trong đoạn\n\n**Câu hỏi:** tín hiệu tập trung ở đầu, giữa hay cuối đoạn? Câu đầu/câu cuối riêng lẻ nhận diện được bao nhiêu?"
    ),
    C(
        "pos = A.style_by_position(dev, ['em_dash','colon','comma','sent_len_mean','question','conclusion_marker','opens_the'])\n"
        "fig, axes = plt.subplots(1, 3, figsize=(15,4.5), sharey=True)\n"
        "for ax, f in zip(axes, ['em_dash','sent_len_mean','comma']):\n"
        "    pos[f].unstack(0)[['đầu','giữa','cuối']].reindex(LABELS).plot.bar(ax=ax, legend=f=='em_dash', width=0.8); ax.set_title(f)\n"
        "savefig('eda_E_position_features')"
    ),
    C(
        "pc = A.position_classifiers(dev)\ndisplay(pc.round(3))\n"
        'msg = (f"**Kết luận E:** chỉ câu đầu (~{pc.mean_words[0]:.0f} từ) đạt BA {pc.balanced_acc[0]:.3f}, chỉ câu cuối {pc.balanced_acc[1]:.3f}, toàn đoạn {pc.balanced_acc[2]:.3f}. "\n'
        "       + ('Câu đầu/cuối mang tín hiệu đáng kể → có thể thêm đặc trưng riêng cho câu đầu/cuối (mở/kết) trong T1.' if max(pc.balanced_acc[:2]) > 0.5*pc.balanced_acc[2] else 'Tín hiệu phân tán trên cả đoạn → ưu tiên mô hình đọc toàn đoạn.'))\n"
        "display(Markdown(msg)); FINDINGS.append(('Câu đầu/cuối riêng lẻ đạt ' + f'{pc.balanced_acc[0]:.2f}/{pc.balanced_acc[1]:.2f} BA', 'Đặc trưng mở/kết trong T1; dùng toàn đoạn cho mô hình chính'))"
    ),
    # ---------- F
    M("## Phần F. Bản đồ quan hệ giữa các mô hình\n\n**Câu hỏi:** mô hình nào gần nhau? Dự đoán trước các cụm khó."),
    C(
        "from src.models.embed import EmbeddingCache\nX_char = A.char_tfidf_matrix(dev.text)\n"
        "emb = EmbeddingCache('sentence-transformers/all-MiniLM-L6-v2').encode(dev.text.tolist(), batch_size=64)\n"
        "D_char = A.centroid_distance(X_char, dev.model)\nD_emb = A.centroid_distance(emb, dev.model)\n"
        "D_sty = A.centroid_distance(A.zscore_cols(st_dev).to_numpy(), dev.model, metric='euclidean')\n"
        "mantel = {f'{a}~{b}': A.mantel(x, y) for (a,x),(b,y) in [(('char',D_char),('emb',D_emb)), (('char',D_char),('style',D_sty)), (('emb',D_emb),('style',D_sty))]}\n"
        "display(pd.DataFrame(mantel).T.round(3))"
    ),
    C(
        "from scipy.cluster.hierarchy import dendrogram\nfig, axes = plt.subplots(2, 3, figsize=(17,10))\n"
        "pal = dict(zip(FAMILY_MODELS, sns.color_palette('tab10')))\n"
        "for j,(nm,D) in enumerate([('char TF-IDF',D_char),('embedding câu',D_emb),('văn phong',D_sty)]):\n"
        "    dendrogram(A.linkage_matrix(D), labels=D.index.tolist(), orientation='right', ax=axes[0,j], leaf_font_size=7); axes[0,j].set_title(f'Dendrogram — {nm}')\n"
        "    xy = A.mds_2d(D); ax = axes[1,j]\n"
        "    for m,r in xy.iterrows(): ax.scatter(r.x, r.y, color=pal[r.family]); ax.annotate(m, (r.x, r.y), fontsize=7)\n"
        "    ax.set_title(f'MDS 2D — {nm}')\n"
        "savefig('eda_F_model_map')"
    ),
    C(
        "near = D_char.where(~np.eye(18, dtype=bool)).stack().nsmallest(12)\n"
        "display(near.rename('cosine distance (char)').to_frame())\n"
        "msg = ('**Kết luận F (dự đoán trước):** các cặp gần nhất theo char TF-IDF: ' + '; '.join(f'{a}–{b}' for a,b in near.index[::2][:6]) +\n"
        "       f\". Kỳ vọng từ cộng đồng: {[sorted(c) for c in A.EXPECTED_HARD_CLUSTERS]}. Ba bản đồ tương quan Mantel r = \" + ', '.join(f\"{k}: {v['spearman_r']:.2f}\" for k,v in mantel.items()) + '. → So với ma trận nhầm lẫn thật ở notebook 04.')\n"
        "display(Markdown(msg)); FINDINGS.append(('Cặp gần nhất: ' + '–'.join(near.index[0]), 'Mô hình 2 tầng (T7) + đặc trưng hư từ cho các cụm anh em'))"
    ),
    # ---------- G
    M(
        "## Phần G. Độ khó nội tại\n\n**Câu hỏi:** nút thắt là dữ liệu, độ dài, hay độ giống nhau giữa các mô hình anh em?"
    ),
    C(
        "from src.eval.metrics import confusion_df, evaluate\nfrom src.utils.io import has_pred, load_pred\n"
        "if has_pred('oof','char_lr'):\n    p,u = load_pred('oof','char_lr'); p = p[pd.Series(range(len(u)), index=u).reindex(dev.uid).values]\n"
        "    pred = np.array(LABELS)[p.argmax(1)]; ba = evaluate(dev.model, p)\n"
        "else:\n    ba_v, pred = A.cv_char_lr(dev.text, dev.model, dev.prompt_id); from src.eval.metrics import evaluate\n"
        "    p = pd.get_dummies(pd.Categorical(pred, categories=LABELS)).to_numpy(float)*0.98+0.001; ba = evaluate(dev.model, p)\n"
        "display(pd.Series(ba).round(4).to_frame('baseline char TF-IDF + LR (5-fold theo prompt)'))\n"
        "cm = confusion_df(dev.model, p)\nfig, ax = plt.subplots(figsize=(9,7.5)); sns.heatmap(cm, cmap='Blues', annot=(cm*100).round().astype(int), fmt='d', annot_kws={'size':6}, ax=ax)\n"
        "ax.set_title('Baseline: ma trận nhầm lẫn (chuẩn hoá theo hàng)'); savefig('eda_G_baseline_confusion')"
    ),
    C(
        "lc = A.learning_curve(dev, sizes=(20, 50, 100, 150))\nif (ARTIFACTS/'ablations.csv').exists():\n"
        "    ab = pd.read_csv(ARTIFACTS/'ablations.csv'); e3 = ab[ab.experiment=='E3']\n"
        "    for r in e3.itertuples():\n        if r.variant in ('1000','5000'): lc.loc[len(lc)] = {'n_per_class': f'+pool {int(r.variant)//1000}k', 'n_per_class_actual': np.nan, 'balanced_acc': r.oof_ba}\n"
        "display(lc)\nax = lc.plot(x='n_per_class', y='balanced_acc', marker='o', figsize=(7,4), legend=False); ax.set_ylabel('BA'); ax.set_title('Đường cong học (char TF-IDF + LR)'); savefig('eda_G_learning_curve')"
    ),
    C(
        "bl = A.ba_by_length(dev.reset_index(drop=True), pred)\ndisplay(bl)\nax = bl.plot.bar(x='length_bin', y='balanced_acc', legend=False, figsize=(6,3.5)); ax.set_title('BA theo nhóm độ dài'); savefig('eda_G_length_curve')"
    ),
    C(
        "fam_gap = ba['family_acc'] - ba['within_family_acc']\nslope = lc.balanced_acc.iloc[min(3,len(lc)-1)] - lc.balanced_acc.iloc[0]\n"
        "msg = (f\"**Kết luận G:** baseline BA = {ba['balanced_acc']:.3f}; family acc = {ba['family_acc']:.3f}, within-family acc = {ba['within_family_acc']:.3f}. \"\n"
        '       f"Tăng từ 20 lên ~100 đoạn/lớp: {slope:+.3f} BA; BA theo độ dài từ {bl.balanced_acc.iloc[0]:.3f} (ngắn) đến {bl.balanced_acc.iloc[-1]:.3f} (dài). "\n'
        "       '→ Nút thắt chính: ' + ('**phân biệt anh em cùng hãng**' if ba['within_family_acc'] < 0.6 else '**dữ liệu**') + ' và **lượng dữ liệu** (đường cong học còn dốc) → thêm pool (T3) và mô hình 2 tầng (T7).')\n"
        "display(Markdown(msg)); FINDINGS.append((f\"Đường cong học còn dốc (+{slope:.2f} BA từ 20→100 đoạn/lớp)\", 'Thêm pool (T3), đo đường cong E3'))"
    ),
    # ---------- H
    M("## Phần H. Tóm tắt EDA — Phát hiện → Hệ quả cho mô hình"),
    C(
        "summary = pd.DataFrame(FINDINGS, columns=['Phát hiện','Hệ quả'])\ndisplay(summary)\n"
        "summary.to_csv('reports/eda_summary.csv', index=False)"
    ),
]

# =============================================================================== 03
nb03 = [
    M(
        "# 03 — Huấn luyện nhiều mô hình\n\nMỗi mô hình chạy `run_cv`: 5 fold theo prompt → lưu OOF → train lại trên toàn bộ dev → "
        "dự đoán Test-Official (chưa chấm điểm) và Test-OOD → ghi `artifacts/results.csv`. "
        "Mô hình đã có OOF sẽ được bỏ qua (đặt `FORCE=True` để chạy lại). Mô hình GPU (T4 e5/Qwen3, T5, T6) tự bỏ qua khi không có CUDA."
    ),
    C(
        SETUP
        + "\nfrom src.train import run_cv\nfrom src.cli import CPU_MODELS, GPU_MODELS\nimport torch\nFORCE = False\nprint('CUDA:', torch.cuda.is_available())\n"
        + USE_SAVED_LINE
    ),
    C("if not USE_SAVED:\n    for name in CPU_MODELS + GPU_MODELS:\n        run_cv(name, force=FORCE)"),
    M("## T8 — Ensemble\n\nTrọng số chọn trên OOF (nested theo fold) + temperature scaling."),
    C(
        "import json\nfrom src.models.ensemble import run_ensemble\nif USE_SAVED:\n"
        "    w = json.load(open(ARTIFACTS/'ensemble_weights.json'))\n"
        "    ens = {'weights': w['weights'], 'T': w['temperature'], 'loo': pd.read_csv(ARTIFACTS/'ensemble_loo.csv')}\n"
        "else:\n    ens = run_ensemble()\ndisplay(pd.Series(ens['weights']).sort_values(ascending=False).round(3).to_frame('trọng số'))\nprint('T =', round(ens['T'],3))\ndisplay(ens['loo'])"
    ),
    M("## Bảng kết quả (CV-Official + Test-OOD)"),
    C("from src.eval.final import results, main_table\nres = results()\ndisplay(main_table(res))"),
    C(
        "r = res[res.run_id!='random'].sort_values('oof_ba')\nfig, ax = plt.subplots(figsize=(8,6))\n"
        "ax.barh(r.run_id, r.oof_ba, xerr=[r.oof_ba-r.oof_ba_ci_low, r.oof_ba_ci_high-r.oof_ba], color='C0', alpha=.8, label='OOF (CV-Official)')\n"
        "ax.scatter(r.ood_ba, r.run_id, color='C3', zorder=3, label='Test-OOD')\nax.axvline(1/18, ls='--', c='grey'); ax.legend(); ax.set_xlabel('balanced accuracy')\n"
        "ax.set_title('BA theo mô hình (thanh lỗi = 95% CI bootstrap theo prompt)'); savefig('train_ba_by_model')"
    ),
    M(
        "## Thí nghiệm có kiểm soát E1–E9\n\nChỉ chạy CV, không đụng Test-Official. Đặt `RUN_ABLATIONS=False` để chỉ đọc kết quả đã có."
    ),
    C(
        "RUN_ABLATIONS = not (ARTIFACTS/'ablations.csv').exists()\nfrom src.experiments.ablations import run_ablations\n"
        "if RUN_ABLATIONS: run_ablations()\nab = pd.read_csv(ARTIFACTS/'ablations.csv'); display(ab.round(4))"
    ),
    C(
        "fig, axes = plt.subplots(2, 3, figsize=(16,8))\n"
        "for ax, e in zip(axes.ravel(), ['E1','E2','E5','E6','E4','E8']):\n"
        "    d = ab[ab.experiment==e]\n    if not len(d): ax.axis('off'); continue\n"
        "    ax.bar(d.variant, d.oof_ba, yerr=[d.oof_ba-d.ci_low, d.ci_high-d.oof_ba], color='C0', alpha=.8)\n"
        "    ax.set_title(e); ax.tick_params(axis='x', rotation=20); ax.set_ylabel('OOF BA')\n"
        "savefig('ablation_bars')"
    ),
    C(
        "fig, axes = plt.subplots(1, 2, figsize=(13,4))\ne3 = ab[ab.experiment=='E3']\n"
        "axes[0].errorbar(e3.variant, e3.oof_ba, yerr=[e3.oof_ba-e3.ci_low, e3.ci_high-e3.oof_ba], marker='o'); axes[0].set_title('E3: BA theo lượng pool mỗi lớp (Q5)'); axes[0].set_xlabel('pool / lớp')\n"
        "e7 = ab[ab.experiment=='E7']\naxes[1].errorbar(e7.variant, e7.oof_ba, yerr=[e7.oof_ba-e7.ci_low, e7.ci_high-e7.oof_ba], marker='o'); axes[1].set_title('E7: chỉ dùng N từ đầu'); axes[1].set_xlabel('N từ')\n"
        "savefig('ablation_curves')\ndisplay(ab[ab.experiment=='E9'].round(4))"
    ),
]

# =============================================================================== 04
nb04 = [
    M(
        "# 04 — Đánh giá, phân tích lỗi, kiểm tra độ bền\n\n"
        "`FINAL = True` **mở Test-Official** — chỉ làm một lần ở cuối dự án (thời điểm mở được ghi vào `artifacts/TEST_UNLOCKED`)."
    ),
    C(
        SETUP
        + "\nfrom src.eval import final as F\nfrom src.utils.io import load_dev_test_ood_pool\nFINAL = True\n"
        + USE_SAVED_LINE
        + "\nif not USE_SAVED:\n    print(F.run_eval(final=FINAL))"
    ),
    M("## 6.1 Bảng kết quả chính"),
    C("res = F.results()\ndisplay(F.main_table(res))\ndisplay(Image(str(FIGURES/'eval_pareto.png')))"),
    C(
        "display(pd.read_csv('reports/eval/paired_bootstrap_oof.csv').round(4))\n"
        "if FINAL: display(pd.read_csv('reports/eval/paired_bootstrap_test.csv').round(4))"
    ),
    C(
        "loo = pd.read_csv(ARTIFACTS/'ensemble_loo.csv')\nax = loo.sort_values('delta_vs_full').plot.barh(x='removed', y='delta_vs_full', legend=False, figsize=(7,4))\n"
        "ax.set_title('Ablation ensemble: ΔBA khi bỏ từng thành phần (âm = thành phần có đóng góp)'); savefig('eval_ensemble_loo')"
    ),
    M("## 6.2 Phân tích lỗi"),
    C(
        "display(Image(str(FIGURES/'eval_confusion_oof.png')))\nif FINAL: display(Image(str(FIGURES/'eval_confusion_test.png')))\n"
        "tc = pd.read_csv('reports/eval/top_confusions_oof.csv'); display(tc.round(3))\n"
        "from src.eda.analysis import EXPECTED_HARD_CLUSTERS\n"
        "hit = [any({a,b} <= c for c in EXPECTED_HARD_CLUSTERS) for a,b in zip(tc['thật'], tc['dự đoán'])]\n"
        "print(f'{sum(hit)}/{len(tc)} cặp nhầm lẫn lớn nhất nằm trong các cụm khó dự đoán trước ở EDA phần F; {tc[\"cùng hãng\"].mean():.0%} là cùng hãng.')"
    ),
    C(
        "rec = pd.read_csv('reports/eval/recall_oof.csv', index_col=0)\nif FINAL: rec['test'] = pd.read_csv('reports/eval/recall_test.csv', index_col=0)['recall']\n"
        "ax = rec.plot.bar(figsize=(12,4)); ax.set_title('Recall từng lớp'); savefig('eval_recall')"
    ),
    C(
        "ce = pd.read_csv('reports/eval/confident_errors_oof.csv')\nprint(len(ce), 'lỗi tự tin (p>0.8) trong OOF — đọc tay 30 lỗi đầu:')\n"
        "for r in ce.head(30).itertuples(): print(f'[{r.model} → {r.pred} p={r.p_pred:.2f}, {r.n_words} từ] {r.text[:260]}\\n')"
    ),
    C(
        "bl = pd.read_csv('reports/eval/ba_by_length_oof.csv'); display(bl)\nap = pd.read_csv('reports/eval/acc_by_prompt_oof.csv')\n"
        "ax = ap.accuracy.plot.hist(bins=20, figsize=(6,3.5)); ax.set_title('Accuracy theo prompt (OOF)'); savefig('eval_acc_by_prompt')\nprint('5 prompt khó nhất:'); display(ap.head(5))"
    ),
    M("## 6.3 Diễn giải mô hình"),
    C(
        "from src.eval.interpret import linear_top_features, shap_style\nm = None if USE_SAVED else (F.load_model('char_lr_pool') or F.load_model('char_lr'))\n"
        "if m is not None:\n    tf = linear_top_features(m, k=12); tf.to_csv('reports/eval/linear_top_features.csv', index=False)\n"
        "else:\n    tf = pd.read_csv('reports/eval/linear_top_features.csv')\ndisplay(tf)"
    ),
    C(
        "dev, test, ood, _ = load_dev_test_ood_pool()\nms = None if USE_SAVED else F.load_model('style_lgbm')\n"
        "if ms is not None:\n    sv = shap_style(ms, dev); sv.to_csv('reports/eval/shap_style.csv')\n"
        "elif (REPORTS/'eval/shap_style.csv').exists():\n    sv = pd.read_csv(REPORTS/'eval/shap_style.csv', index_col=0)\n"
        "else:\n    sv = None\nif sv is not None:\n    top = sv.mean(1).nlargest(20).index\n"
        "    fig, ax = plt.subplots(figsize=(12,6)); sns.heatmap(sv.loc[top], cmap='magma', ax=ax); ax.set_title('Mean |SHAP| — đặc trưng văn phong × lớp (T1 LightGBM)'); savefig('eval_shap_style')"
    ),
    C(
        "import torch\nif (ARTIFACTS/'models/deberta_base').exists():\n    from src.eval.interpret import gradient_x_input\n"
        "    # điểm đã chuẩn hoá về [-1, 1] trong từng đoạn; in 12 token đóng góp mạnh nhất (+ đẩy về lớp dự đoán)\n"
        "    for t, toks in zip(dev.text.head(3), gradient_x_input(str(ARTIFACTS/'models/deberta_base'), dev.text.head(3).tolist())):\n"
        "        top = sorted(toks, key=lambda x: -abs(x[1]))[:12]\n"
        "        print(t[:160].replace(chr(10), ' '), '...')\n        print('   ', ', '.join(f'{w}({s:+.2f})' for w, s in top), '\\n')\nelse:\n"
        "    print('Không có artifacts/models/deberta_base (mô hình T5 nằm ở output Kaggle) — bỏ qua attribution token.')"
    ),
    M("## 6.4 Kiểm tra độ bền (Q6)"),
    C(
        "rob = pd.read_csv('reports/eval/robustness_ood.csv')\nif FINAL: rob = pd.concat([rob, pd.read_csv('reports/eval/robustness_test.csv')])\n"
        "piv = rob.pivot_table(index=['set','model'], columns='perturbation', values='balanced_acc')\n"
        "display(piv[['original','first_128_words','first_64_words','first_32_words','ascii_punct']].round(3))\n"
        "fig, axes = plt.subplots(1, rob.set.nunique(), figsize=(14,4.5), squeeze=False)\n"
        "for ax,(s,g) in zip(axes[0], rob.groupby('set')):\n    g.pivot(index='model', columns='perturbation', values='delta').drop(columns='original').plot.bar(ax=ax); ax.set_title(f'ΔBA so với gốc — {s}'); ax.axhline(0,c='k',lw=.8)\n"
        "savefig('eval_robustness')"
    ),
    C(
        "import glob\nfor f in sorted(glob.glob('reports/eval/paraphrase_*.csv')): print(f); display(pd.read_csv(f).round(3))"
    ),
    C(
        "for f in ['reports/eval/calibration.csv'] + (['reports/eval/calibration_final.csv'] if FINAL else []): display(pd.read_csv(f).round(4))\n"
        "for p in sorted(FIGURES.glob('eval_reliability_*.png')): display(Image(str(p)))"
    ),
    C(
        "if FINAL:\n    tm = pd.read_csv('reports/eval/test_metrics.csv')\n    display(tm[['model','test_balanced_acc','test_ba_group_hungarian','test_family_acc','test_within_family_acc','test_log_loss','test_ece']].round(4))"
    ),
]

if __name__ == "__main__":
    for name, cells in [("01_build_data", nb01), ("02_eda", nb02), ("03_train", nb03), ("04_evaluate", nb04)]:
        nbf.write(nb(cells), ROOT / "notebooks" / f"{name}.ipynb")
        print("wrote", name)
