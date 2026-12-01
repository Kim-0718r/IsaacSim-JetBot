"""Shared offline Qwen loading and inference; dependencies load only when called."""
from pathlib import Path
from jetbot.vlm.prompts import MODEL_ID


def load_model(model_id=MODEL_ID, device="cuda", load_in_4bit=False):
    import torch
    from transformers import (
        AutoConfig, AutoProcessor, BitsAndBytesConfig,
        Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration,
    )

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or a CUDA-enabled environment.")
    if load_in_4bit and device != "cuda":
        raise ValueError("This project's 4-bit mode requires CUDA")
    dtype = torch.float16 if device == "cuda" else torch.float32
    config = AutoConfig.from_pretrained(model_id, local_files_only=True)
    model_classes = {
        "qwen2_vl": Qwen2VLForConditionalGeneration,
        "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
    }
    if config.model_type not in model_classes:
        raise ValueError(f"Unsupported vision model type: {config.model_type}")
    options = {}
    if load_in_4bit:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = model_classes[config.model_type].from_pretrained(
        model_id, local_files_only=True, dtype=dtype, device_map={"": device}, **options
    ).eval()
    return model, processor


def build_prompt(processor, question, include_image=True):
    content = ([{"type": "image"}] if include_image else []) + [{"type": "text", "text": question}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def classify_text(model, processor, prompt, max_new_tokens=12):
    """Actual text-only inference: no image token, image tensor or dummy image."""
    import torch
    inputs = processor(text=[prompt], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()


def classify_image(model, processor, prompt, path: Path, max_new_tokens=12) -> str:
    import torch
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = output[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
