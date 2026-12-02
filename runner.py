# tlhub-gpu Colab runner — kéo lô việc từ GitHub (thailymmo/tlhub-gpu-jobs), chạy trên GPU, đẩy kết quả lên nhánh out-<lô>, rồi TỰ NGẮT runtime.
import os, json, glob, subprocess, time, shutil
from google.colab import userdata, runtime
try:
    def sh(c): print('$', c[:120], flush=True); subprocess.run(c, shell=True, check=True)
    os.makedirs(os.path.expanduser('~/.ssh'), exist_ok=True)
    import base64; _k = userdata.get('TLGPU_DEPLOY_KEY').strip(); _k = _k if _k.startswith('-----') else base64.b64decode(_k).decode()
    open(os.path.expanduser('~/.ssh/id_ed25519'), 'w').write(_k.strip() + '\n'); os.chmod(os.path.expanduser('~/.ssh/id_ed25519'), 0o600)
    sh('ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null')
    sh('git config --global user.email gpu@tlhub.cloud; git config --global user.name tlhub-gpu')
    R = '/content/jobs'
    if not os.path.exists(R): sh(f'git clone -q --depth 1 git@github.com:thailymmo/tlhub-gpu-jobs.git {R}')
    else: sh(f'cd {R} && git pull -q')
    batches = sorted(glob.glob(f'{R}/batches/*/jobs.json'))
    print(len(batches), 'lô chờ', flush=True)
    if batches:
            sh('pip -q install -U diffusers transformers accelerate safetensors kornia timm einops hf_transfer')
            os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'
            import torch
            from PIL import Image
            NEG = 'text, watermark, logo, letters, deformed hands, extra fingers, blurry, lowres, cartoon, cgi, oversaturated'
            pipe = seg = None
            for bf in batches:
                B = os.path.dirname(bf); bid = os.path.basename(B); jobs = json.load(open(bf)); OUT = f'/content/out/{bid}'; os.makedirs(OUT, exist_ok=True)
                print('== lô', bid, len(jobs), 'việc', flush=True)
                for j in jobs:
                    t = time.time()
                    try:
                        if j['kind'] == 'img':
                            if pipe is None:
                                from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler
                                pipe = StableDiffusionXLPipeline.from_pretrained('SG161222/RealVisXL_V5.0_Lightning', torch_dtype=torch.float16, variant='fp16', use_safetensors=True).to('cuda')
                                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True, algorithm_type='sde-dpmsolver++'); pipe.enable_vae_tiling()
                            w, h = j['size']
                            pipe(prompt=j['prompt'] + ', photorealistic, natural light, high detail, 35mm photo', negative_prompt=NEG, width=w, height=h, num_inference_steps=6, guidance_scale=1.6).images[0].save(f"{OUT}/{j['id']}.png")
                        elif j['kind'] == 'cutout':
                            if seg is None:
                                from transformers import AutoModelForImageSegmentation
                                from torchvision import transforms
                                seg = AutoModelForImageSegmentation.from_pretrained('ZhengPeng7/BiRefNet', trust_remote_code=True).to('cuda').half().eval()
                                tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
                            im = Image.open(f"{B}/{j['in']}").convert('RGB')
                            with torch.no_grad(): pred = seg(tf(im).unsqueeze(0).to('cuda').half())[-1].sigmoid().cpu()[0].squeeze().float()
                            mask = transforms.ToPILImage()(pred).resize(im.size); im.putalpha(mask)
                            bb = mask.point(lambda v: 255 if v > 20 else 0).getbbox(); (im.crop(bb) if bb else im).save(f"{OUT}/{j['id']}.png")
                        print(' ', j['kind'], j['name'], round(time.time() - t, 1), 's', flush=True)
                    except Exception as e: print('  LỖI', j['kind'], j['name'], repr(e)[:200], flush=True)
                # đẩy kết quả lên nhánh riêng của lô, xoá lô khỏi main
                W = f'/content/push-{bid}'; shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
                for f in glob.glob(f'{OUT}/*.png'): shutil.copy(f, W)
                json.dump({'batch': bid, 'n': len(glob.glob(f'{W}/*.png')), 'gpu': torch.cuda.get_device_name(0)}, open(f'{W}/done.json', 'w'))
                sh(f'cd {W} && git init -q -b out-{bid} && git add -A && git commit -qm "kết quả {bid}" && git push -q -f git@github.com:thailymmo/tlhub-gpu-jobs.git out-{bid}')
                sh(f'cd {R} && git rm -rq batches/{bid} && git commit -qm "xong {bid}" && git push -q')
finally:
    print('Ngắt runtime để không tốn compute units', flush=True)
    time.sleep(3); runtime.unassign()
