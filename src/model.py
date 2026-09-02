"""Model assembly / 模型装配.

Builds the three-branch architecture of the paper on top of Stable Diffusion 1.5
Inpainting:

    text prompt (JSON)         -> CLIP text encoder      -> cross-attention
    front-view SVG template    -> CLIP image encoder     -> IP-Adapter (c_app)
    affine-aligned SVG template-> ControlNet             -> residuals   (c_geo)

Note that c_app enters as a *CLIP image embedding* through IP-Adapter decoupled
cross-attention, while c_geo enters as a *raw aligned RGB image* that ControlNet
encodes internally. The two paths are complementary, not interchangeable.

注意：c_app 以 CLIP 图像嵌入的形式经 IP-Adapter 解耦交叉注意力注入，而 c_geo 以
原始对齐模板图的形式直接进入 ControlNet 分支并在其内部编码。两条通路互补而不可互换。
"""

import config  # noqa: F401  -- must precede transformers/diffusers imports

import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DPMSolverMultistepScheduler,
    PNDMScheduler,
    StableDiffusionControlNetInpaintPipeline,
    StableDiffusionInpaintPipeline,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from safetensors.torch import load_file
from transformers import (
    CLIPImageProcessor,
    CLIPTextModel,
    CLIPTokenizer,
    CLIPVisionModelWithProjection,
)


def get_models(
        model_base=config.MODEL_BASE,
        model_ip_adapter=config.MODEL_IP_ADAPTER,
        model_controlnet=config.MODEL_CONTROLNET,
        use_ip_adapter=True,
    ):
    """Load every sub-module on CPU in fp32, with the pretrained base weights.

    This is the *training* entry point: the SD1.5-Inpainting UNet and the Canny
    ControlNet weights are the initialisation, so they must actually be read.
    Inference uses `build_inference_pipeline`, which skips them.

    这是训练入口：SD1.5-Inpainting 的 UNet 与 Canny ControlNet 权重就是初始化值，
    因此必须真正读取。推理请用 build_inference_pipeline，它会跳过这两份权重。

    With IP-Adapter loaded the UNet holds 722 state-dict keys; without it, 686.
    加载 IP-Adapter 后 UNet 有 722 个权重 key，不加载则为 686 个。
    """
    pipeline = StableDiffusionInpaintPipeline.from_pretrained(model_base, torch_dtype=torch.float32).to("cpu")
    if use_ip_adapter:
        pipeline.load_ip_adapter(model_ip_adapter, subfolder="models", weight_name="ip-adapter_sd15.bin")

    noise_scheduler = pipeline.scheduler
    noise_scheduler.set_timesteps(1000)

    tokenizer = pipeline.tokenizer
    text_encoder = pipeline.text_encoder
    vae = pipeline.vae
    unet = pipeline.unet
    image_encoder = pipeline.image_encoder

    controlnet = ControlNetModel.from_pretrained(model_controlnet).to("cpu")

    return noise_scheduler, tokenizer, text_encoder, vae, unet, image_encoder, controlnet


def build_inference_pipeline(
        unet_weight_file=None,
        controlnet_weight_file=None,
        scheduler_name=config.INFER_SCHEDULER,
        ip_adapter_scale=config.INFER_IP_ADAPTER_SCALE,
        device='cuda:0',
        model_base=config.MODEL_BASE,
        model_ip_adapter=config.MODEL_IP_ADAPTER,
        model_controlnet=config.MODEL_CONTROLNET,
    ):
    """Assemble the released `full_v2` model, ready for inference.

    Every UNet and ControlNet parameter is supplied by our checkpoint, so the base
    SD1.5-Inpainting UNet (3.4 GB) and the Canny ControlNet (1.4 GB) are never read:
    they are instantiated from their *configs* on the meta device and materialised
    directly from our weights. What still comes from the Hub is only what we do not
    ship and do not train -- VAE, CLIP text encoder, tokenizer, scheduler config, and
    the IP-Adapter CLIP image encoder.

    UNet 与 ControlNet 的每一个参数都由我们的 checkpoint 提供，因此基座 UNet（3.4 GB）
    与 Canny ControlNet（1.4 GB）根本不会被读取：它们仅由 config 在 meta 设备上建出
    架构，再由我们的权重直接实体化。仍需从 Hub 获取的只有我们既不发布也不训练的部分：
    VAE、CLIP 文本编码器、tokenizer、scheduler 配置，以及 IP-Adapter 的 CLIP 图像编码器。

    `load_ip_adapter` is called for its *architecture surgery*, not for its weights:
    it installs `encoder_hid_proj` and swaps in the decoupled cross-attention
    processors, taking the UNet from 686 to 722 state-dict keys. There is no
    serialised form of this -- `save_pretrained`/`from_pretrained` silently drops all
    36 IP-Adapter keys -- so the surgery has to be replayed at every load.

    调用 load_ip_adapter 是为了它的架构改造而非权重：它装入 encoder_hid_proj 并替换为
    解耦交叉注意力 processor，使 UNet 的 key 从 686 变为 722。这一步没有序列化形式——
    save_pretrained/from_pretrained 会静默丢弃全部 36 个 IP-Adapter key——因此每次加载
    都必须重放这次改造。

    Weights are loaded with `strict=True`: a key mismatch means the checkpoint and
    the architecture disagree, which must fail loudly rather than degrade silently.
    Because the skeleton starts out on the meta device, `strict=True` is also what
    guarantees every parameter got a real tensor; the explicit scan afterwards covers
    the rest of the pipeline, where a stray meta tensor would otherwise surface as an
    opaque error inside `.to(device)`.

    权重以 strict=True 加载：key 不匹配意味着 checkpoint 与架构不一致，此时必须
    立即报错而不是静默降级。由于骨架初始位于 meta 设备，strict=True 同时保证了每个
    参数都拿到了真实张量；随后的扫描则覆盖管线其余组件——否则遗漏的 meta 张量只会在
    .to(device) 内部以语义模糊的报错形式暴露出来。

    fp32 is intentional. On Tesla V100 the fp16 path overflows in AdaLayerNorm, and
    all numbers reported in the paper were produced in fp32.
    fp32 是有意为之：V100 上 fp16 路径会在 AdaLayerNorm 溢出，且论文所有数值均在
    fp32 下产生。
    """
    unet_weight_file = unet_weight_file or config.UNET_WEIGHT_FILE
    controlnet_weight_file = controlnet_weight_file or config.CONTROLNET_WEIGHT_FILE

    # Architecture only -- no parameter storage is allocated and no base weight file
    # is touched. 只建架构：不分配参数存储，也不读取任何基座权重文件。
    with init_empty_weights():
        unet = UNet2DConditionModel.from_config(
            UNet2DConditionModel.load_config(model_base, subfolder='unet'))
        controlnet = ControlNetModel.from_config(
            ControlNetModel.load_config(model_controlnet))

    vae = AutoencoderKL.from_pretrained(model_base, subfolder='vae', torch_dtype=torch.float32)
    text_encoder = CLIPTextModel.from_pretrained(model_base, subfolder='text_encoder',
                                                 torch_dtype=torch.float32)
    tokenizer = CLIPTokenizer.from_pretrained(model_base, subfolder='tokenizer')
    base_scheduler = PNDMScheduler.from_pretrained(model_base, subfolder='scheduler')

    # Loaded here rather than left to `load_ip_adapter`: that helper ends its own load
    # with `.to(self.device)`, and while the UNet skeleton is still on meta the pipeline
    # reports its device as `meta`, which would wipe the encoder we just read.
    #
    # 此处自行加载而不交给 load_ip_adapter：该辅助函数在加载完后会执行 .to(self.device)，
    # 而 UNet 骨架尚在 meta 上时管线的 device 会被推断为 meta，从而抹掉刚读入的编码器。
    image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        model_ip_adapter, subfolder='models/image_encoder', torch_dtype=torch.float32)

    if scheduler_name == 'unipc':
        scheduler = UniPCMultistepScheduler.from_config(base_scheduler.config)
    elif scheduler_name == 'dpm++':
        scheduler = DPMSolverMultistepScheduler.from_config(base_scheduler.config)
    else:  # 'pndm': keep the scheduler the base model was trained with
        scheduler = base_scheduler

    pipeline = StableDiffusionControlNetInpaintPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        controlnet=controlnet,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=CLIPImageProcessor(),
        image_encoder=image_encoder,
        requires_safety_checker=False,
    )
    # Architecture surgery only (686 -> 722 keys): the image encoder is already in place,
    # and the IP-Adapter weights themselves are superseded by our checkpoint below.
    pipeline.load_ip_adapter(model_ip_adapter, subfolder='models',
                             weight_name='ip-adapter_sd15.bin')

    # assign=True is required: the skeleton's parameters are meta tensors, which cannot
    # be copied into. assign=True 是必需的：骨架参数是 meta 张量，无法被 copy_ 写入。
    unet.load_state_dict(load_file(unet_weight_file), strict=True, assign=True)
    controlnet.load_state_dict(load_file(controlnet_weight_file), strict=True, assign=True)

    # Covers every component, not just the two meta-built ones: `pipeline.to(device)`
    # raises an opaque "cannot copy out of meta tensor" if anything was left behind.
    # 覆盖所有组件而非仅 meta 构建的那两个：一旦有遗漏，pipeline.to(device) 会抛出
    # 语义模糊的 "cannot copy out of meta tensor"。
    leftover = [f'{component}.{name}'
                for component, module in pipeline.components.items()
                if isinstance(module, torch.nn.Module)
                for name, tensor in (*module.named_parameters(), *module.named_buffers())
                if tensor.device.type == 'meta']
    if leftover:
        raise RuntimeError(
            f'{len(leftover)} tensor(s) were never materialised and are still on the meta '
            f'device, e.g. {leftover[:3]}. The checkpoint does not cover this architecture.')

    pipeline.set_ip_adapter_scale(ip_adapter_scale)

    return pipeline.to(device)
