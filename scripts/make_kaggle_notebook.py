"""Sinh MỘT notebook tự chứa để chạy toàn bộ dự án trên Kaggle (GPU T4 ×2):

    python scripts/make_kaggle_notebook.py   ->  notebooks/kaggle_name_that_llm.ipynb

Notebook nhúng toàn bộ mã nguồn (src/, configs/, scripts/verify_build.py) bằng %%writefile,
gắn dữ liệu đã xử lý từ Kaggle Dataset (scripts/package_kaggle.py), rồi chạy:
kiểm tra build -> train song song (GPU0, GPU1, 2 luồng CPU) -> ensemble -> E8/E9 -> EDA -> đánh giá -> báo cáo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_notebooks as MN

M, C = MN.M, MN.C

EMBED = (
    sorted([p for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in p.parts])
    + sorted((ROOT / "configs").rglob("*.yaml"))
    + [ROOT / "scripts" / "verify_build.py", ROOT / "requirements.txt"]
)

INTRO = """# Name That LLM — toàn bộ pipeline trên Kaggle (GPU T4 ×2)

Phân loại 18 lớp: đoạn văn 40–250 từ do mô hình nào viết. Notebook này **tự chứa**: toàn bộ mã nguồn được ghi ra
`/kaggle/working/name-that-llm` bằng `%%writefile`, sau đó chạy lại mọi bước cần GPU/thời gian dài.

**Trước khi chạy**
1. *Settings → Accelerator*: **GPU T4 ×2**; *Internet*: **On** (tải mô hình Hugging Face, cài thư viện).
2. *Add Input*: Kaggle Dataset dữ liệu đã xử lý (`name-that-llm-processed`, tạo bằng `scripts/package_kaggle.py`).
3. (Tuỳ chọn) *Add Input* dữ liệu cuộc thi **Name That LLM** — nếu có `train.csv` thật, notebook sẽ dựng lại bộ dữ liệu
   thay cho `official_proxy` (cần Internet để tải các nguồn pool qua kagglehub, ~30 phút).
4. (Tuỳ chọn, chạy tiếp) *Add Input* output của lần chạy trước của chính notebook này — `artifacts/` được chép lại;
   mô hình đã có OOF được bỏ qua, mô hình đang dở được chạy tiếp theo từng fold.
5. Chạy bằng **Save Version → Save & Run All (Commit)** (giới hạn 12 giờ/phiên).

**Thời gian ước tính (T4 ×2, 4 vCPU):** kiểm tra GPU ~10 phút; train song song ~6–8 giờ
(GPU0: DeBERTa-v3-base rồi DeBERTa-v3-large; GPU1: 3 mô hình embedding rồi LoRA Qwen3-1.7B; CPU: TF-IDF/văn phong/2 tầng
+ E1–E7 ~3,5 giờ); sau đó ensemble, EDA, đánh giá, báo cáo ~1,5 giờ. Bước kiểm tra GPU in ước lượng thời gian thật của từng
mô hình; mô hình tuỳ chọn (DeBERTa-large) tự bỏ nếu vượt `MAX_TRAIN_HOURS`. Hết giờ thì fold đã xong vẫn được giữ để chạy tiếp.

**Quy tắc**: chia tập theo `prompt_id`; Test-Official chỉ mở **một lần** ở phần đánh giá cuối (`OPEN_TEST`)."""

FLAGS = """# ===================== CẤU HÌNH =====================
REBUILD_DATA      = "auto"   # "auto": dựng lại nếu có train.csv thật của cuộc thi trong /kaggle/input; True / False để ép
RUN_CPU_MODELS    = True     # T0 mốc sàn, T1 văn phong, T2 TF-IDF, T3 TF-IDF + pool, T7 phân cấp 2 tầng
RUN_GPU_MODELS    = True     # T4 embedding, T5 DeBERTa-v3, T6 LoRA LLM
RUN_DEBERTA_LARGE = True     # T5: thêm DeBERTa-v3-large sau base (tự bỏ nếu ước lượng vượt ngân sách giờ)
RUN_LORA          = "kaggle" # "kaggle" = Qwen3-1.7B fp16 (vừa T4); "8b" = Qwen3-8B 4-bit (nên dùng A100); None = bỏ
RUN_ABLATIONS     = True     # E1–E9
RUN_EDA           = True     # EDA phần A–H
OPEN_TEST         = True     # mở Test-Official MỘT lần ở cuối (ghi artifacts/TEST_UNLOCKED)
FORCE             = False    # True = train lại cả mô hình đã có OOF
MAX_TRAIN_HOURS   = 8.5      # dừng các tiến trình train sau ngần này giờ (fold đã xong được giữ để chạy tiếp)
SEED              = 42"""

PIP = """%%capture pip_log
# torchao 0.10 có sẵn trên Kaggle làm peft >= 0.17 lỗi; ta không dùng torchao
!pip uninstall -y -q torchao
# tokenizer DeBERTa-v3 (spm.model) cần sentencepiece + protobuf; nâng CÙNG LÚC để tránh lỗi "Protobuf Gencode/Runtime"
!pip install -q -U sentencepiece protobuf
!pip install -q "scikit-learn>=1.5" "lightgbm>=4.0" "shap>=0.45" "transformers>=4.51" "accelerate>=0.33" "peft>=0.13" "bitsandbytes>=0.43" "sentence-transformers>=3.0" "huggingface_hub>=0.30" "mlflow-skinny>=2.14" sqlalchemy alembic "kagglehub>=0.3" pyyaml psutil nbformat joblib pyarrow scipy matplotlib seaborn packaging"""

HF_TOKEN = """# HF_TOKEN không bắt buộc (mọi mô hình dùng đều công khai); có thì tải nhanh hơn, ít bị giới hạn tốc độ.
# Thêm ở Add-ons -> Secrets với tên HF_TOKEN.
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('Dùng HF_TOKEN từ Kaggle Secrets')
except Exception:
    print('Không có HF_TOKEN — tải ẩn danh (đủ dùng)')"""

ENV_CHECK = """# Kiểm tra môi trường: phiên bản thư viện, import toàn bộ mã dự án, GPU, MLflow, ổ đĩa, RAM, kết nối Hugging Face
import importlib.metadata as md, importlib, tempfile, psutil, torch
from packaging.version import Version
print(pip_log.stderr[-1500:] if pip_log.stderr.strip() else 'pip: không có lỗi')
REQ = {'torch': '2.2', 'transformers': '4.51', 'peft': '0.13', 'accelerate': '0.33',
       'sentence-transformers': '3.0', 'sentencepiece': '0.1.99', 'protobuf': '3.20', 'huggingface-hub': '0.30',
       'scikit-learn': '1.5', 'lightgbm': '4.0', 'shap': '0.45', 'scipy': '1.11', 'pandas': '2.1', 'numpy': '1.26',
       'pyarrow': '14', 'matplotlib': '3.8', 'seaborn': '0.13', 'PyYAML': '6.0', 'psutil': '5.9', 'joblib': '1.3',
       'mlflow-skinny': '2.14', 'SQLAlchemy': '2.0', 'alembic': '1.0', 'kagglehub': '0.3', 'nbformat': '5.9'}
if RUN_LORA == '8b': REQ['bitsandbytes'] = '0.43'   # chỉ cấu hình Qwen3-8B 4-bit cần
rows, bad = [], []
for p, mn in REQ.items():
    try: v = md.version(p); ok = Version(v.split('+')[0]) >= Version(mn)
    except md.PackageNotFoundError: v, ok = 'THIẾU', False
    rows.append((p, v, '>= ' + mn, 'OK' if ok else 'LỖI')); bad += [] if ok else [p]
try: rows.append(('torchao', md.version('torchao'), '(không dùng)', 'đã vá trong mã'))
except md.PackageNotFoundError: rows.append(('torchao', 'không cài', '(không dùng)', 'OK'))
import pandas as pd
display(pd.DataFrame(rows, columns=['gói', 'phiên bản', 'yêu cầu', 'trạng thái']))
assert not bad, f'Thiếu/cũ: {bad}'
from sentencepiece import sentencepiece_model_pb2  # bắt lỗi lệch phiên bản protobuf ngay tại đây
# import mọi module của dự án trong tiến trình con (bắt lỗi cú pháp / import trước khi chạy dài)
mods = sorted(p.relative_to(WORK).with_suffix('').as_posix().replace('/', '.').replace('.__init__', '') for p in (WORK / 'src').rglob('*.py'))
code = 'import importlib,sys\\nfor m in sys.argv[1:]: importlib.import_module(m)\\nprint(len(sys.argv)-1, "module OK")'
r = subprocess.run([sys.executable, '-c', code, *mods], cwd=WORK, capture_output=True, text=True)
print(r.stdout.strip() or r.stderr[-3000:]); assert r.returncode == 0, 'Lỗi import mã dự án'
# GPU
n = torch.cuda.device_count()
for i in range(n):
    pr = torch.cuda.get_device_properties(i)
    print(f'GPU{i}: {pr.name}, {pr.total_memory/2**30:.1f} GB, compute {pr.major}.{pr.minor}, bf16 phần cứng: {pr.major >= 8}')
if RUN_GPU_MODELS:
    assert n >= 1, 'Chưa bật GPU: Settings -> Accelerator -> GPU T4 x2'
    if n < 2: print('CHÚ Ý: chỉ có 1 GPU -> mọi mô hình GPU chạy tuần tự, lâu gấp đôi')
    x = torch.randn(256, 256, device='cuda', dtype=torch.float16); assert torch.isfinite(x @ x).all()
# MLflow (SQLite) — chỉ cảnh báo nếu lỗi, runs.jsonl luôn được ghi
try:
    import mlflow
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        mlflow.set_tracking_uri('sqlite:///' + d + '/t.db'); mlflow.set_experiment('check')
        with mlflow.start_run(): mlflow.log_metric('x', 1.0)
    print('MLflow SQLite: OK')
except Exception as e: print('MLflow: KHÔNG dùng được (chỉ ghi artifacts/runs.jsonl):', str(e)[:200])
vm = psutil.virtual_memory(); print(f'RAM {vm.total/2**30:.1f} GB, CPU {os.cpu_count()} lõi')
for d in ['/kaggle/working', str(Path.home())]:
    if Path(d).exists(): print(d, f'trống {shutil.disk_usage(d).free/2**30:.0f} GB')
from huggingface_hub import HfApi
t0 = time.time(); HfApi().model_info('microsoft/deberta-v3-base'); print(f'Hugging Face Hub: OK ({time.time()-t0:.1f}s)')"""

DIRS = sorted(
    {p.relative_to(ROOT).parent.as_posix() for p in EMBED}
    | {"data/raw", "data/processed", "data/splits", "artifacts", "reports/figures", "logs", "notebooks"}
)

WORKDIR = f"""import os, sys, shutil, subprocess, time, json, glob, gc
from pathlib import Path
WORK = Path('/kaggle/working/name-that-llm') if Path('/kaggle/working').exists() else Path.cwd() / 'name-that-llm'
for d in {DIRS!r}:
    (WORK / d).mkdir(parents=True, exist_ok=True)
os.chdir(WORK); sys.path.insert(0, str(WORK))
os.environ.update(PYTHONWARNINGS='ignore', TOKENIZERS_PARALLELISM='false', MLFLOW_DISABLE_AGENT_HINT='1')
print('WORK =', WORK)"""

DATA = """import pandas as pd
INPUT = Path(os.environ.get('KAGGLE_INPUT_DIR', '/kaggle/input'))
def rglob_input(name, must=None):
    if not INPUT.exists(): return []
    return sorted(p for p in INPUT.rglob(name) if must is None or must in str(p))

proc = [p.parent for p in rglob_input('official.parquet') if p.parent.name == 'processed' and (p.parent / 'pool.parquet').exists()]
proc = proc[0] if proc else None
comp_train = [p for p in rglob_input('train.csv', 'name-that-llm') if 'processed' not in str(p)]
is_proxy = proc is None or bool(pd.read_parquet(proc / 'official.parquet', columns=['is_proxy']).is_proxy.any())
rebuild = REBUILD_DATA if isinstance(REBUILD_DATA, bool) else (proc is None or (bool(comp_train) and is_proxy))
print('dataset đã xử lý:', proc, '| train.csv cuộc thi:', comp_train[:1], '| proxy:', is_proxy, '| dựng lại:', rebuild)

def run(cmd, log=None):
    print('$', cmd, flush=True)
    p = subprocess.run(['bash', '-c', cmd + (f' 2>&1 | tee {log}; exit ${{PIPESTATUS[0]}}' if log else '')], cwd=WORK)
    if p.returncode: raise RuntimeError(f'lệnh lỗi ({p.returncode}): {cmd}')

if rebuild:
    for d in ['data/processed', 'data/splits']:
        dd = WORK / d
        if dd.is_symlink(): dd.unlink()
        dd.mkdir(parents=True, exist_ok=True)
    run('python -u -m src.cli download', 'logs/download.log')
    run('python -u -m src.cli data --jobs 4', 'logs/data.log')
else:
    assert proc is not None, 'Chưa gắn dataset đã xử lý (name-that-llm-processed) vào notebook!'
    root_ds = proc.parent
    for f in proc.glob('*.parquet'):                       # parquet lớn: symlink, không chép
        dst = WORK / 'data/processed' / f.name
        if dst.is_symlink() or dst.exists(): dst.unlink()
        try: dst.symlink_to(f)
        except OSError: shutil.copy2(f, dst)
    for f in (root_ds / 'splits').glob('*'): shutil.copy2(f, WORK / 'data/splits' / f.name)
    for f in (root_ds / 'reports').glob('*'): shutil.copy2(f, WORK / 'reports' / f.name)
    if (root_ds / 'SOURCES.md').exists(): shutil.copy2(root_ds / 'SOURCES.md', WORK / 'data/raw/SOURCES.md')
print(sorted(p.name for p in (WORK / 'data/processed').iterdir()), sorted(p.name for p in (WORK / 'data/splits').iterdir()))"""

RESUME = """prev = [p.parent for p in rglob_input('results.csv') if p.parent.name == 'artifacts' and 'name-that-llm' in str(p)]
for a in prev:
    print('chép artifacts từ lần chạy trước:', a)
    shutil.copytree(a, WORK / 'artifacts', dirs_exist_ok=True, symlinks=False)
    ev = a.parent / 'reports'
    if ev.exists(): shutil.copytree(ev, WORK / 'reports', dirs_exist_ok=True)
if not prev: print('Không có artifacts cũ — chạy từ đầu.')"""

VERIFY = """run('python -u scripts/verify_build.py', 'logs/verify_build.log')"""

KSETUP = """import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, warnings
from IPython.display import display, Markdown, Image, clear_output
warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40); pd.set_option('display.max_colwidth', 120)
sns.set_theme(style='whitegrid', font_scale=0.9)
ROOT = WORK
from src.config import FIGURES, REPORTS, ARTIFACTS
from src.labels import LABELS, FAMILY_MAP, FAMILY_MODELS
def savefig(name):
    plt.tight_layout(); plt.savefig(FIGURES / f'{name}.png', dpi=130); plt.show()
USE_SAVED = False  # notebook Kaggle luôn tính lại ensemble / đánh giá từ mô hình vừa train"""

PLAN = """import torch, signal
from src.config import model_config
from src.utils.io import has_pred
NGPU = torch.cuda.device_count() if RUN_GPU_MODELS else 0
print('GPU:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
force = ' --force' if FORCE else ''
lora = {'kaggle': ['lora_qwen_kaggle'], '8b': ['lora_qwen']}.get(RUN_LORA, [])
GPU_PLAN = {'gpu0': ['deberta_base'] + (['deberta_large'] if RUN_DEBERTA_LARGE else []),
            'gpu1': ['embed_mpnet', 'embed_e5', 'embed_qwen3'] + lora}
if NGPU == 1: GPU_PLAN = {'gpu0': GPU_PLAN['gpu0'] + GPU_PLAN['gpu1']}
if NGPU == 0: GPU_PLAN = {}; print('Không có GPU -> bỏ qua T4/T5/T6.')
CPU_PLAN = {'cpuA': ['random', 'majority', 'style_lr', 'style_lgbm', 'char_lr', 'word_svc', 'nbsvm', 'hierarchical', 'char_lr_pool'],
            'cpuB': ['word_svc_pool', 'nbsvm_pool']} if RUN_CPU_MODELS else {}
done = lambda n: has_pred('oof', n) and has_pred('test', n) and has_pred('ood', n) and not FORCE
abl_done = set(pd.read_csv(ARTIFACTS / 'ablations.csv').experiment) if (ARTIFACTS / 'ablations.csv').exists() and not FORCE else set()
abl = [e for e in ['E1', 'E2', 'E5', 'E6', 'E7', 'E3', 'E4'] if e not in abl_done] if RUN_ABLATIONS else []
PLAN = [(n, w) for w, ns in {**CPU_PLAN, **GPU_PLAN}.items() for n in ns]
display(pd.DataFrame([{'mô hình': n, 'tầng': model_config(n)['tier'], 'tiến trình': w,
                       'mô hình nền': model_config(n).get('params', {}).get('model_name', '-'),
                       'trạng thái': 'đã có (bỏ qua)' if done(n) else 'sẽ train'} for n, w in PLAN]))
print('Thí nghiệm sẽ chạy trên cpuB:', abl)"""

PREFETCH = """# Tải trước MỌI mô hình HF cần dùng (chỉ tệp PyTorch cần thiết, có thử lại), sau đó các tiến trình train/kiểm tra
# chạy OFFLINE từ cache: không tải trùng giữa 4 tiến trình, không bị giới hạn tốc độ giữa chừng.
from src.utils.hf_prefetch import prefetch, repos_for
repos = repos_for([n for ns in GPU_PLAN.values() for n in ns], eda=RUN_EDA, paraphrase=True)
display(prefetch(repos))
print(f"Ổ đĩa còn trống: {shutil.disk_usage(str(Path.home())).free/2**30:.0f} GB")
WORKER_ENV = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_DISABLE_PROGRESS_BARS': '1',
              'TRANSFORMERS_VERBOSITY': 'error', 'TQDM_MININTERVAL': '60', 'PYTHONUNBUFFERED': '1'}"""

GPUCHECK = """# Thử nhanh MỌI mô hình GPU (vài bước train thật + dự đoán + lưu/nạp lại) song song trên 2 GPU, đo tốc độ.
gpu_todo = {w: [n for n in ns if not done(n)] for w, ns in GPU_PLAN.items()}
checks = {}
for i, (w, ns) in enumerate(gpu_todo.items()):
    if ns:
        log = open(WORK / 'logs' / f'gpucheck_{w}.log', 'w')
        checks[w] = subprocess.Popen(['bash', '-c', f'python -u -m src.cli gpucheck {" ".join(ns)}'], cwd=WORK, stdout=log,
                                     stderr=subprocess.STDOUT, env=dict(os.environ, **WORKER_ENV, CUDA_VISIBLE_DEVICES=str(i)))
rc = {w: p.wait() for w, p in checks.items()}
gc_rows = [json.loads(Path(f).read_text()) for f in glob.glob(str(ARTIFACTS / 'gpucheck' / '*.json'))]
gc_tab = pd.DataFrame(gc_rows).set_index('model') if gc_rows else pd.DataFrame()
if len(gc_tab): display(gc_tab.reindex([n for ns in gpu_todo.values() for n in ns]).round(3))
for w, code in rc.items():
    if code:
        print(open(WORK / 'logs' / f'gpucheck_{w}.log').read()[-6000:])
        raise RuntimeError(f'gpucheck {w} LỖI -> dừng trước khi train dài (xem log ở trên)')
for w, ns in gpu_todo.items():   # ngân sách giờ: bỏ mô hình tuỳ chọn nếu ước lượng vượt
    tot = sum(float(gc_tab.est_hours.get(n, 0)) for n in ns) if len(gc_tab) else 0
    if tot > MAX_TRAIN_HOURS and 'deberta_large' in ns:
        ns.remove('deberta_large'); PLAN = [x for x in PLAN if x[0] != 'deberta_large']
        print(f'{w}: ước lượng {tot:.1f} giờ > {MAX_TRAIN_HOURS} -> bỏ deberta_large')
    print(f'{w}: {ns} — ước lượng {sum(float(gc_tab.est_hours.get(n, 0)) for n in ns) if len(gc_tab) else 0:.1f} giờ')"""

LAUNCH = """workers = {}   # tên -> (danh sách lệnh, CUDA_VISIBLE_DEVICES, số luồng CPU)
for i, (w, ns) in enumerate(gpu_todo.items()):
    if ns: workers[w] = ([f'python -u -m src.cli train {" ".join(ns)}{force}'], str(i), 1)
if 'cpuA' in CPU_PLAN: workers['cpuA'] = ([f'python -u -m src.cli train {" ".join(CPU_PLAN["cpuA"])}{force}'], '', 2)
cmdB = ([f'python -u -m src.cli train {" ".join(CPU_PLAN["cpuB"])}{force}'] if 'cpuB' in CPU_PLAN else []) + \\
       ([f'python -u -m src.cli ablations {" ".join(abl)}'] if abl else [])
if cmdB: workers['cpuB'] = (cmdB, '', 2)

procs, T_START = {}, time.time()
for name, (cmds, cuda, threads) in workers.items():
    env = dict(os.environ, **WORKER_ENV, CUDA_VISIBLE_DEVICES=cuda, OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads))
    log = open(WORK / 'logs' / f'{name}.log', 'a')
    procs[name] = (subprocess.Popen(['bash', '-c', ' ; '.join(cmds)], cwd=WORK, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True), WORK / 'logs' / f'{name}.log')
    print(f'[{name}] CUDA={cuda or "-"}  ' + ' ; '.join(cmds))"""

WAIT = """def tail(path, n=3):
    try: return [l.rstrip()[:160] for l in open(path, encoding='utf-8', errors='replace').read().splitlines() if l.strip()][-n:]
    except FileNotFoundError: return []

def status():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip() if torch.cuda.is_available() else ''
    import psutil; vm = psutil.virtual_memory()
    return f'RAM {vm.used/2**30:.1f}/{vm.total/2**30:.1f} GB | GPU: ' + out.replace(chr(10), ' ; ')

while True:
    alive = [n for n, (p, _) in procs.items() if p.poll() is None]
    clear_output(wait=True)
    print(f'{time.strftime("%H:%M:%S")} — đã chạy {(time.time()-T_START)/3600:.2f} giờ — còn chạy: {alive}')
    print(status())
    for n, (p, log) in procs.items():
        print(f'--- {n} ({"chạy" if p.poll() is None else f"xong, mã {p.returncode}"})')
        for l in tail(log): print('   ', l)
    if not alive: break
    if time.time() - T_START > MAX_TRAIN_HOURS * 3600:
        print(f'Hết ngân sách {MAX_TRAIN_HOURS} giờ -> dừng các tiến trình còn chạy (fold đã xong được giữ lại).')
        for n in alive: os.killpg(os.getpgid(procs[n][0].pid), signal.SIGTERM)
        time.sleep(30); break
    time.sleep(120)
for n, (p, log) in procs.items():
    if p.returncode not in (0, None):
        print(f'!!! {n} kết thúc với mã {p.returncode} — 40 dòng cuối {log}:'); print(chr(10).join(tail(log, 40)))"""

STATUS = """# Trạng thái từng mô hình theo kế hoạch: OK / LỖI (artifacts/failures/) / chưa xong (hết ngân sách giờ)
res_all = pd.read_csv(ARTIFACTS / 'results.csv').set_index('run_id') if (ARTIFACTS / 'results.csv').exists() else pd.DataFrame()
rows = []
for n, w in PLAN:
    fail = ARTIFACTS / 'failures' / f'{n}.txt'
    st = 'OK' if done(n) or (has_pred('oof', n) and has_pred('test', n)) else ('LỖI' if fail.exists() else 'chưa xong')
    r = res_all.loc[n] if n in res_all.index else {}
    rows.append({'mô hình': n, 'tầng': model_config(n)['tier'], 'tiến trình': w, 'trạng thái': st,
                 'OOF BA': r.get('oof_ba', np.nan), 'Test-OOD BA': r.get('ood_ba', np.nan),
                 'train toàn phần (s)': r.get('train_time_s', np.nan)})
status_tab = pd.DataFrame(rows); display(status_tab.round(4))
for f in sorted((ARTIFACTS / 'failures').glob('*.txt')):
    print(f'!!! {f.stem}:'); print(f.read_text()[-3000:])"""

GPU_FOLDS = """# T4/T5/T6: BA từng fold + đường loss khi train (đọc từ artifacts/runs.jsonl và logs/gpu*.log)
import re
runs = [json.loads(l) for l in open(ARTIFACTS / 'runs.jsonl', encoding='utf-8')] if (ARTIFACTS / 'runs.jsonl').exists() else []
gpu_names = [n for ns in GPU_PLAN.values() for n in ns]
fold_rows = [{'mô hình': r['run'], **{f'fold {m["fold"]}': m['balanced_acc'] for m in r['fold_metrics']}}
             for r in runs if r['run'] in gpu_names]
if fold_rows: display(pd.DataFrame(fold_rows).drop_duplicates('mô hình', keep='last').set_index('mô hình').round(4))
else: print('Chưa có mô hình GPU nào hoàn tất.')
curves = {}   # (mô hình, fold) -> [(step, loss)]
for lf in sorted((WORK / 'logs').glob('gpu[0-9].log')):
    buf = []
    for line in open(lf, encoding='utf-8', errors='replace'):
        m = re.search(r'\\] step (\\d+)/\\d+ loss ([\\d.]+)', line)
        if m: buf.append((int(m.group(1)), float(m.group(2)))); continue
        m = re.search(r'\\[run_cv\\] (\\S+) fold (\\d+):', line)
        if m: curves[(m.group(1), int(m.group(2)))] = buf; buf = []
hf = [n for n in gpu_names if model_config(n)['class'] in ('deberta', 'lora')]
if curves and hf:
    fig, axes = plt.subplots(1, len(hf), figsize=(6 * len(hf), 3.8), squeeze=False)
    for ax, n in zip(axes[0], hf):
        for (mn, k), c in curves.items():
            if mn == n and c: ax.plot(*zip(*c), label=f'fold {k}', lw=1)
        ax.set_title(f'{n}: loss khi train'); ax.set_xlabel('bước tối ưu'); ax.legend(fontsize=7)
    savefig('train_loss_gpu_models')"""

ABL_POST = """from src.experiments.ablations import run_ablations
if RUN_ABLATIONS:
    try: run_ablations(['E8', 'E9'])
    except Exception as e: print('E8/E9 lỗi:', e)
ab = pd.read_csv(ARTIFACTS / 'ablations.csv') if (ARTIFACTS / 'ablations.csv').exists() else pd.DataFrame()
display(ab.round(4))"""

EDA_FREE = """for _v in ['dev', 'ood', 'pool', 'ps', 'st_dev', 'st_ps', 'allst', 'X_char', 'emb', 'd']:
    globals().pop(_v, None)
gc.collect(); torch.cuda.empty_cache()"""

REPORT = """from src.report.final_report import write_final_report
write_final_report()
display(Markdown(open(REPORTS / 'final_report.md', encoding='utf-8').read()))"""

PACK = """import zipfile
# gói kết quả nhẹ để tải về (không gồm trọng số mô hình): reports/, kết quả, OOF/test/OOD preds, log
z = Path('/kaggle/working/ntl_results.zip') if Path('/kaggle/working').exists() else WORK.parent / 'ntl_results.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for pat in ['reports/**/*', 'artifacts/*.csv', 'artifacts/*.json', 'artifacts/*.jsonl', 'artifacts/TEST_UNLOCKED',
                'artifacts/oof/*', 'artifacts/test/*', 'artifacts/ood/*', 'logs/*.log', 'configs/**/*', 'data/splits/*']:
        for f in glob.glob(str(WORK / pat), recursive=True):
            if os.path.isfile(f): zf.write(f, os.path.relpath(f, WORK))
print(z, f'{z.stat().st_size/2**20:.1f} MB')
# symlink dữ liệu trỏ vào /kaggle/input không cần lưu trong output
for f in (WORK / 'data/processed').glob('*'):
    if f.is_symlink(): f.unlink()
for d in ['artifacts/models', 'artifacts/cache', 'artifacts/oof_folds', 'data/processed', 'reports']:
    if (WORK / d).exists(): print(subprocess.run(['du', '-sh', str(WORK / d)], capture_output=True, text=True).stdout.strip())"""

FINAL_CHECK = """# Kiểm tra cuối: không mô hình/thí nghiệm nào lỗi; liệt kê mô hình chưa xong do hết ngân sách giờ
fails = sorted(f.stem for f in (ARTIFACTS / 'failures').glob('*.txt'))
missing = [n for n, _ in PLAN if not (has_pred('oof', n) and has_pred('test', n))]
print('Mô hình có kết quả:', [n for n, _ in PLAN if n not in missing])
if missing and not fails:
    print('Chưa xong do hết giờ:', missing, '-> gắn output của version này làm Input rồi chạy lại để train tiếp.')
if fails:
    raise RuntimeError(f'Có lỗi: {fails} — chi tiết trong artifacts/failures/ và ô trạng thái ở mục 4')
print('HOÀN TẤT — không có lỗi.')"""


def strip_setup(cell):
    kind, src = cell
    if kind == "code" and src.startswith(MN.SETUP):
        src = src[len(MN.SETUP) :].lstrip("\n")
    return (kind, src)


def guard(cell, cond):
    """Bọc một ô code trong `if <cond>:` (ô không có chuỗi nhiều dòng nên thụt lề an toàn)."""
    kind, src = cell
    if kind != "code":
        return cell
    assert '"""' not in src and "'''" not in src
    return ("code", f"if {cond}:\n" + "\n".join("    " + line for line in src.splitlines()))


def code_cells():
    cells = [
        M(
            "## 2. Mã nguồn dự án\n\nMỗi ô dưới đây ghi một tệp của dự án (`src/`, `configs/`, `scripts/verify_build.py`). "
            "Logic nằm trong các tệp này; các phần sau chỉ gọi chúng."
        )
    ]
    group = None
    for p in EMBED:
        rel = p.relative_to(ROOT).as_posix()
        g = rel.rsplit("/", 1)[0] if "/" in rel else "."
        if g != group:
            cells.append(M(f"### `{g}/`"))
            group = g
        text = p.read_text(encoding="utf-8")
        if not text.strip():  # %%writefile từ chối ô rỗng
            text = "# package marker\n"
        cells.append(C(f"%%writefile {rel}\n{text}"))
    return cells


def build():
    nb01_show = [strip_setup(c) for c in MN.nb01[3:]]
    nb02 = [strip_setup(c) for c in MN.nb02]
    nb03 = MN.nb03
    nb04 = [strip_setup(c) for c in MN.nb04]
    nb04[1] = (
        "code",
        nb04[1][1].replace("FINAL = True", "FINAL = OPEN_TEST").replace(MN.USE_SAVED_LINE, "USE_SAVED = False"),
    )
    assert "FINAL = OPEN_TEST" in nb04[1][1] and "USE_SAVED = False" in nb04[1][1]

    cells = [M(INTRO), M("## 1. Cấu hình và môi trường"), C(FLAGS), C(PIP), C(WORKDIR), C(HF_TOKEN)]
    cells += code_cells()
    cells += [M("### Kiểm tra môi trường (dừng ngay nếu thiếu thư viện / GPU / lỗi import)"), C(ENV_CHECK)]
    cells += [
        M(
            "## 3. Dữ liệu\n\nGắn dataset đã xử lý (symlink), hoặc dựng lại từ nguồn thô nếu có `train.csv` thật của cuộc thi."
        ),
        C(DATA),
        M("Chép `artifacts/` của lần chạy trước (nếu có) để chạy tiếp."),
        C(RESUME),
        M("### Kiểm tra bất biến của bộ dữ liệu (37 kiểm tra; dừng nếu có FAIL)"),
        C(VERIFY),
        C(KSETUP),
        M("### Tổng quan bộ dữ liệu (notebook 01)"),
        *nb01_show,
    ]
    cells += [
        M(
            "## 4. Huấn luyện song song\n\n"
            "| tiến trình | mô hình |\n|---|---|\n"
            "| **gpu0** | T5 DeBERTa-v3-base → DeBERTa-v3-large |\n"
            "| **gpu1** | T4 embedding (all-mpnet, e5-large, Qwen3-Embedding) → T6 LoRA Qwen3-1.7B |\n"
            "| **cpuA** | T0 random/majority, T1 văn phong (LR, LightGBM), T2 char/word/NB-SVM, T7 2 tầng, T3 char + pool |\n"
            "| **cpuB** | T3 word-SVM/NB-SVM + pool, rồi thí nghiệm E1, E2, E5, E6, E7, E3, E4 |\n\n"
            "Mỗi mô hình: 5 fold theo prompt → OOF → fit lại toàn bộ dev → dự đoán Test-Official (chưa chấm) và Test-OOD. "
            "Log: `logs/<tiến trình>.log`; kết quả: `artifacts/results.csv`; lỗi: `artifacts/failures/`."
        ),
        C(PLAN),
        M("### Tải trước mô hình Hugging Face"),
        C(PREFETCH),
        M(
            "### Kiểm tra GPU trước khi train dài\n\nMỗi mô hình GPU chạy vài bước train thật (đúng cấu hình fp16/LoRA), "
            "dự đoán, lưu rồi nạp lại; đo thời gian mỗi bước để ước lượng tổng thời gian. Lỗi ở đây dừng notebook sau vài phút."
        ),
        C(GPUCHECK),
        M("### Chạy 4 tiến trình nền"),
        C(LAUNCH),
        M("Theo dõi đến khi xong (cập nhật mỗi 2 phút)."),
        C(WAIT),
        M("### Trạng thái từng mô hình"),
        C(STATUS),
        M("### T4 / T5 DeBERTa / T6 LoRA — BA từng fold và đường loss"),
        C(GPU_FOLDS),
        M("## 5. Kết quả, ensemble (T8), thí nghiệm E1–E9"),
    ]
    cells += nb03[3:9]  # T8 ensemble, bảng kết quả, biểu đồ BA
    cells += [C(ABL_POST)] + [guard(c, "len(ab)") for c in nb03[10:]]
    cells += [M("## 6. EDA chuyên sâu (notebook 02)\n\nChạy khi `RUN_EDA = True`.")]
    cells += [guard(c, "RUN_EDA") for c in nb02[1:]]
    cells += [
        C(EDA_FREE),
        M(
            "## 7. Đánh giá, phân tích lỗi, độ bền (notebook 04)\n\n"
            "`OPEN_TEST = True` mở **Test-Official** — chỉ một lần."
        ),
        *nb04[1:],
    ]
    cells += [M("## 8. Báo cáo cuối và đóng gói kết quả"), C(REPORT), C(PACK), C(FINAL_CHECK)]
    return cells


if __name__ == "__main__":
    cells = build()
    n = MN.nb(cells)
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.metadata["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}
    out = ROOT / "notebooks" / "kaggle_name_that_llm.ipynb"
    nbf.write(n, out)
    print(
        f"wrote {out} — {len(cells)} ô, {sum(len(c[1]) for c in cells) / 1024:.0f} KB mã/markdown, "
        f"{len(EMBED)} tệp nhúng"
    )
