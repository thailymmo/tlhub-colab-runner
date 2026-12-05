# tlhub-gpu Colab runner — kéo lô việc từ GitHub (thailymmo/tlhub-gpu-jobs), chạy trên GPU, đẩy kết quả lên nhánh out-<lô>.
# Hết việc thì chờ thêm IDLE giây xem có lô mới (khỏi tải lại model); quá IDLE thì TỰ NGẮT runtime. Lỗi ở đâu cũng ngắt.
import os, json, glob, subprocess, time, shutil, base64
from google.colab import userdata, runtime
IDLE = 0  # xong lô là ngắt ngay (user dặn: không để phiên treo)
R = '/content/jobs'
def sh(c): print('$', c[:120], flush=True); subprocess.run(c, shell=True, check=True)
try:
    os.makedirs(os.path.expanduser('~/.ssh'), exist_ok=True)
    k = userdata.get('TLGPU_DEPLOY_KEY').strip(); k = k if k.startswith('-----') else base64.b64decode(k).decode()
    open(os.path.expanduser('~/.ssh/id_ed25519'), 'w').write(k.strip() + '\n'); os.chmod(os.path.expanduser('~/.ssh/id_ed25519'), 0o600)
    sh('ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null')
    sh('git config --global user.email gpu@tlhub.cloud; git config --global user.name tlhub-gpu')
    if not os.path.exists(R): sh(f'git clone -q --depth 1 git@github.com:thailymmo/tlhub-gpu-jobs.git {R}')
    sh('nvidia-smi -L')
    import importlib.util as iu
    need = [m for m in ['diffusers', 'transformers', 'accelerate', 'kornia', 'timm', 'einops', 'hf_transfer', 'sentencepiece', 'imageio', 'imageio_ffmpeg'] if iu.find_spec(m) is None]
    need = [{'imageio_ffmpeg': 'imageio-ffmpeg'}.get(m, m) for m in need]
    if need: sh('pip -q install ' + ' '.join(need))  # KHÔNG -U: giữ nguyên torch CUDA của Colab
    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
    import torch
    assert torch.cuda.is_available(), f'KHÔNG CÓ GPU (torch {torch.__version__}) — kiểm tra loại runtime'
    GPU = torch.cuda.get_device_name(0); print('GPU', GPU, 'torch', torch.__version__, flush=True)
    from PIL import Image
    NEG = 'text, watermark, logo, letters, deformed hands, extra fingers, blurry, lowres, cartoon, cgi, oversaturated'
    M = {}

    def do_img(j, B, OUT):
        if 'img' not in M:
            from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
            p = StableDiffusionXLPipeline.from_pretrained('SG161222/RealVisXL_V5.0_Lightning', torch_dtype=torch.float16, variant='fp16', use_safetensors=True).to('cuda')
            p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True, algorithm_type='sde-dpmsolver++'); p.vae.enable_tiling(); M['img'] = p
        w, h = j['size']
        M['img'](prompt=j['prompt'] + ', photorealistic, natural light, high detail, 35mm photo', negative_prompt=NEG, width=w, height=h, num_inference_steps=6, guidance_scale=1.6).images[0].save(f"{OUT}/{j['id']}.png")

    def do_cutout(j, B, OUT):
        from torchvision import transforms
        if 'cut' not in M:
            from transformers import AutoModelForImageSegmentation
            M['cut'] = AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet', trust_remote_code=True).to('cuda').half().eval()
        tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        im = Image.open(f"{B}/{j['in']}").convert('RGB')
        with torch.no_grad(): pred = M['cut'](tf(im).unsqueeze(0).to('cuda').half())[-1].sigmoid().cpu()[0].squeeze().float()
        mask = transforms.ToPILImage()(pred).resize(im.size)
        import numpy as np, scipy.ndimage as ndi
        a = np.array(mask); lab, n = ndi.label(a > 128)
        if n > 1:  # giữ mảng lớn + mảng ≥5% mảng lớn nhất → bỏ mẩu vụn
            sizes = ndi.sum(np.ones_like(a), lab, range(1, n + 1)); keep = [i + 1 for i, v in enumerate(sizes) if v >= 0.05 * sizes.max()]
            a = np.where(ndi.binary_dilation(np.isin(lab, keep), iterations=6), a, 0).astype('uint8'); mask = Image.fromarray(a)
        im.putalpha(mask)
        bb = mask.point(lambda v: 255 if v > 20 else 0).getbbox(); (im.crop(bb) if bb else im).save(f"{OUT}/{j['id']}.png")

    def do_depth(j, B, OUT):
        if 'depth' not in M:
            from transformers import pipeline
            M['depth'] = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Large-hf', device=0)
        im = Image.open(f"{B}/{j['in']}").convert('RGB')
        d = M['depth'](im)['depth'].resize(im.size)  # sáng = gần
        from PIL import ImageFilter  # nới vùng gần + làm mềm viền → không bóng ma/nhân đôi ở mép người khi lệch 2.5D
        sm = d.convert('L').resize((d.width // 4, d.height // 4), Image.LANCZOS).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(4))
        sm.resize(d.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(3)).save(f"{OUT}/{j['id']}.png")

    def do_loop(j, B, OUT):
        # ảnh → video 5 giây (LTX-Video), rồi ghép xuôi+ngược thành vòng lặp liền mạch
        if 'loop' not in M:
            for k in [k for k in M if k != 'loop']: del M[k]
            torch.cuda.empty_cache()
            from diffusers import LTXImageToVideoPipeline
            from huggingface_hub import snapshot_download
            from transformers import T5EncoderModel
            # bỏ T5 fp32 19GB của repo gốc → dùng T5 bf16 9,5GB tương đương (cùng kiến trúc) — tổng tải ~28GB → ~18GB
            ltx = snapshot_download('Lightricks/LTX-Video', allow_patterns=['model_index.json', 'scheduler/*', 'transformer/*', 'vae/*', 'text_encoder/config.json', 'tokenizer/tokenizer_config.json'])
            te = T5EncoderModel.from_pretrained('city96/t5-v1_1-xxl-encoder-bf16', torch_dtype=torch.bfloat16)
            # tokenizer: transformers mới đọc spiece.model của LTX hỏng → dùng tokenizer.json của t5-base (spiece.model giống hệt, md5 9d15ef55…)
            from transformers import T5TokenizerFast
            tok = T5TokenizerFast.from_pretrained('google-t5/t5-base', model_max_length=128)
            p = LTXImageToVideoPipeline.from_pretrained(ltx, text_encoder=te, tokenizer=tok, torch_dtype=torch.bfloat16); p.enable_model_cpu_offload(); M['loop'] = p
        from diffusers.utils import export_to_video
        im = Image.open(f"{B}/{j['in']}").convert('RGB'); W0, H0 = im.size
        w, h = (768, 512) if W0 >= H0 else (512, 768); im = im.resize((w, h))
        frames = M['loop'](image=im, prompt=j['prompt'] + ', subtle slow motion, static camera, cinematic, high quality',
                           negative_prompt='camera shake, zoom, pan, fast motion, distorted, warped, text, watermark, low quality',
                           width=w, height=h, num_frames=97, num_inference_steps=40, guidance_scale=3.0).frames[0]
        raw = f"/content/{j['id']}-raw.mp4"; export_to_video(frames, raw, fps=24)
        # KHÔNG ghép xuôi+ngược (xe chạy lùi, nước chảy ngược) → làm chậm 1,7× bằng nội suy, nối cuối→đầu hoà mờ 1,2s
        slow = f"/content/{j['id']}-slow.mp4"
        sh(f"ffmpeg -loglevel error -y -i {raw} -vf 'setpts=1.7*PTS,minterpolate=fps=24:mi_mode=mci:mc_mode=aobmc:vsbmc=1' -c:v libx264 -crf 16 -an {slow}")
        D = float(subprocess.run(f'ffprobe -v error -show_entries format=duration -of csv=p=0 {slow}', shell=True, capture_output=True, text=True).stdout); F = 1.2
        fx = f"[0:v]split[a][b];[a]trim=start={F},setpts=PTS-STARTPTS[body];[b]trim=end={F},setpts=PTS-STARTPTS[head];[body][head]xfade=transition=fade:duration={F}:offset={D - 2 * F:.3f},format=yuv420p[v]"
        sh(f"ffmpeg -loglevel error -y -i {slow} -filter_complex '{fx}' -map '[v]' -c:v libx264 -crf 20 -movflags +faststart -an {OUT}/{j['id']}.mp4")
        sh(f"ffmpeg -loglevel error -y -i {OUT}/{j['id']}.mp4 -c:v libvpx-vp9 -b:v 0 -crf 36 -row-mt 1 -an {OUT}/{j['id']}.webm")
        sh(f"ffmpeg -loglevel error -y -i {OUT}/{j['id']}.mp4 -frames:v 1 -q:v 3 {OUT}/{j['id']}.jpg")  # poster = khung đầu vòng lặp

    # Nhạc nền không lời — ACE-Step 1.5 (code + weights MIT, dùng thương mại được). Chạy trong venv riêng (uv sync, torch 2.10 cu128)
    # để không đụng torch/transformers của Colab; một tiến trình làm HẾT việc music của lô (model nạp 1 lần).
    ACE_SHA = 'ca1e85fe9430179831e6bc6be790c332190a3866'; ACE = '/content/ACE-Step-1.5'
    MUSIC_GEN = r'''
import json, os, subprocess, sys, time, traceback
import torch
from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music
jobs, OUT, ROOT = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
# T4 (7.5) không có bf16 → DiT tự chọn fp16. LM 1.7B ở fp16 ra NaN (thử 05/12: 'probability tensor contains inf/nan')
# → LM float32 (~6,8GB), offload CPU khi không dùng để DiT có chỗ. Không torch.compile.
# USE_LM=0 (lượt 2, cho việc lượt 1 hỏng): chỉ DiT, không LM.
USE_LM = os.environ.get('USE_LM', '1') == '1'; bf16 = torch.cuda.get_device_capability(0)[0] >= 8
jobs = [j for j in jobs if not os.path.exists(f'{OUT}/{j["id"]}.wav')]
if not jobs: sys.exit(0)
errs = {}
try:
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=ROOT, config_path='acestep-v15-turbo', device='cuda', compile_model=False,
                                     offload_to_cpu=False, quantization=None, prefer_source='huggingface')
    if not ok: raise RuntimeError('DiT: ' + msg[-800:])
    llm = LLMHandler()
    if USE_LM:
        msg, ok = llm.initialize(checkpoint_dir=os.path.join(ROOT, 'checkpoints'), lm_model_path='acestep-5Hz-lm-1.7B', backend='pt', device='cuda',
                                 offload_to_cpu=not bf16, dtype=None if bf16 else torch.float32)
        if not ok: raise RuntimeError('LM: ' + msg[-800:])
except Exception:
    tb = traceback.format_exc()[-1500:]; print(tb, flush=True)
    json.dump({j['id']: 'nạp model lỗi:\n' + tb for j in jobs}, open('/content/music-errors.json', 'w')); sys.exit(1)
for j in jobs:
    t = time.time(); secs = float(j['secs'])
    for think in [USE_LM]:
        try:
            p = GenerationParams(task_type='text2music', caption=j['prompt'] + ', instrumental, no vocals, gentle intro, clean ending',
                                 lyrics='[Instrumental]', instrumental=True, duration=secs + 3, inference_steps=8, shift=3.0, thinking=think)
            r = generate_music(dit, llm, p, GenerationConfig(batch_size=2, audio_format='wav'), save_dir=f'/content/music-raw/{j["id"]}')
            if not r.success: raise RuntimeError(f'{r.error} | {r.status_message}'[-800:])
            for k, a in enumerate(r.audios[:2]):
                dst = f'{OUT}/{j["id"]}{"" if k == 0 else "-b"}.wav'  # 2 phương án: <ten>.wav và <ten>-b.wav
                af = f'atrim=0:{secs},afade=t=in:d=0.4,afade=t=out:st={secs - 2.5}:d=2.5,loudnorm=I=-16:TP=-1.5:LRA=11'
                subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', a['path'], '-af', af, '-ar', '44100', '-ac', '2', '-c:a', 'pcm_s16le', dst], check=True)
            print('  music', j['name'], 'LM' if think else 'không LM', round(time.time() - t, 1), 's', flush=True); errs.pop(j['id'], None); break
        except Exception:
            errs[j['id']] = traceback.format_exc()[-1500:]; print('  LỖI music', j['name'], 'LM' if think else 'không LM', errs[j['id']][-300:], flush=True)
            if 'device-side assert' in errs[j['id']] or 'CUDA error' in errs[j['id']]:  # context CUDA hỏng → dừng, lượt sau làm tiếp
                json.dump(errs, open('/content/music-errors.json', 'w')); sys.exit(2)
        torch.cuda.empty_cache()
json.dump(errs, open('/content/music-errors.json', 'w'))
'''

    def do_music(j, B, OUT):
        if M.get('music') != B:  # lần đầu trong lô: cài + chạy tất cả việc music của lô
            for k in list(M): del M[k]
            torch.cuda.empty_cache()
            if not os.path.exists(ACE): sh(f'git clone -q https://github.com/ACE-Music/ACE-Step-1.5.git {ACE} && cd {ACE} && git checkout -q {ACE_SHA}')
            if shutil.which('uv') is None: sh('pip -q install uv')
            sh(f'cd {ACE} && env -u UV_CONSTRAINT -u UV_BUILD_CONSTRAINT -u VIRTUAL_ENV uv sync -q')
            mj = [x for x in json.load(open(f'{B}/jobs.json')) if x['kind'] == 'music']
            json.dump(mj, open('/content/music-jobs.json', 'w')); open('/content/music_gen.py', 'w').write(MUSIC_GEN)
            if os.path.exists('/content/music-errors.json'): os.remove('/content/music-errors.json')
            # env tối giản: biến của Colab (PYTHONPATH=/env/python, MPLBACKEND inline, UV_CONSTRAINT…) làm hỏng venv riêng
            env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LD_LIBRARY_PATH', 'CUDA_HOME', 'NVIDIA_VISIBLE_DEVICES', 'LANG') if k in os.environ}
            env.update(TORCH_COMPILE_DISABLE='1', ACESTEP_DOWNLOAD_SOURCE='huggingface', PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
            gen = f'uv run --no-sync python /content/music_gen.py /content/music-jobs.json {OUT} {ACE}'
            # lượt 1 có LM; lượt 2 (tiến trình mới, CUDA sạch) chỉ DiT cho việc lượt 1 chưa xong; lượt 3 thử lại lần nữa
            cmd = (f'cd {ACE} && uv run --no-sync python -c "import torch;print(\\"venv torch\\",torch.__version__,torch.cuda.is_available())" '
                   f'&& {{ USE_LM=1 {gen}; USE_LM=1 {gen}; USE_LM=0 {gen}; }}')
            r = subprocess.run(['bash', '-c', f'set -o pipefail; ( {cmd} ) 2>&1 | tee /content/music.log'], env=env)
            shutil.copy('/content/music.log', f'{OUT}/music-log.txt')  # đẩy về cùng kết quả để xem lỗi
            M['music'] = B; M['music_rc'] = r.returncode
        if not os.path.exists(f"{OUT}/{j['id']}.wav"):
            e = json.load(open('/content/music-errors.json')).get(j['id']) if os.path.exists('/content/music-errors.json') else None
            raise RuntimeError(e or f"music_gen thoát mã {M.get('music_rc')}:\n" + open('/content/music.log', errors='replace').read()[-1500:])

    TASKS = {'img': do_img, 'cutout': do_cutout, 'depth': do_depth, 'loop': do_loop, 'music': do_music}
    last = time.time()
    while True:
        sh(f'cd {R} && git pull -q --rebase')
        batches = sorted(glob.glob(f'{R}/batches/*/jobs.json'))
        if not batches:
            if time.time() - last > IDLE: print('Hết việc', IDLE, 's — ngắt', flush=True); break
            time.sleep(5); continue
        for bf in batches:
            B = os.path.dirname(bf); bid = os.path.basename(B); jobs = json.load(open(bf)); OUT = f'/content/out/{bid}'; os.makedirs(OUT, exist_ok=True)
            need = open(f'{B}/need.txt').read().strip().split(',') if os.path.exists(f'{B}/need.txt') else []
            if need and not any(g.upper() in GPU.upper() for g in need):  # vd. xin L4 mà Colab cấp T4 → KHÔNG chạy, ngắt ngay (tlgpu tự đưa lô về hàng đợi)
                print('SAI GPU', GPU, '∉', need, '— bỏ lô, ngắt', flush=True); raise SystemExit(0)
            print('== lô', bid, len(jobs), 'việc', flush=True)
            errs = {}
            for j in jobs:
                t = time.time()
                try: TASKS[j['kind']](j, B, OUT); print(' ', j['kind'], j['name'], round(time.time() - t, 1), 's', flush=True)
                except Exception as e:
                    import traceback; errs[j['id']] = traceback.format_exc()[-1500:]; print('  LỖI', j['kind'], j['name'], repr(e)[:200], flush=True)
            W = f'/content/push-{bid}'; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
            for f in glob.glob(f'{OUT}/*'): shutil.copy(f, W)
            json.dump({'batch': bid, 'n': len(os.listdir(W)), 'gpu': GPU, 'errors': errs}, open(f'{W}/done.json', 'w'), ensure_ascii=False)
            sh(f'cd {W} && git init -q -b out-{bid} && git add -A && git commit -qm "kết quả {bid}" && git push -q -f git@github.com:thailymmo/tlhub-gpu-jobs.git out-{bid}')
            sh(f'cd {R} && git rm -rq batches/{bid} && git commit -qm "xong {bid}" && git push -q')
        last = time.time()
finally:
    print('Ngắt runtime để không tốn compute units', flush=True)
    time.sleep(3); runtime.unassign()
