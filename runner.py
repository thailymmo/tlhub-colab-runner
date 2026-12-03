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

    TASKS = {'img': do_img, 'cutout': do_cutout, 'depth': do_depth, 'loop': do_loop}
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
