"""Adapter SmolVLM2 local; không tự tải model trong inference."""
import json
from pathlib import Path
from .text_output import PlainTextObservation


MODEL_ID = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
MODEL_REVISION = '7b375e1b73b11138ff12fe22c8f2822d8fe03467'


def build_prompt(context):
    if set(context) != {'tile_timestamps'}:
        raise ValueError('Only tile timestamps may be sent to the VLM')
    return (
        'The image is a 2x2 chronological video grid, oldest to newest. '
        'Describe the main visible action in one short English sentence. '
        'Return only that sentence as plain text, at most 500 characters. '
        'Do not include JSON, labels, markdown, scores or explanations. '
        'Tile timestamps in seconds: ' + json.dumps(context['tile_timestamps'], allow_nan=False)
    )


class SmolVLMClient:
    def __init__(self, model_path, adapter_path=None, device='cuda', max_new_tokens=128):
        root = Path(model_path).resolve()
        for name in ('config.json', 'model.safetensors', 'tokenizer_config.json'):
            if not (root/name).is_file():
                raise FileNotFoundError(root/name)
        if adapter_path is not None and not Path(adapter_path).is_dir():
            raise FileNotFoundError(adapter_path)
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.dtype = torch.bfloat16 if device.startswith('cuda') else torch.float32
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForImageTextToText.from_pretrained(
            root, local_files_only=True, trust_remote_code=False,
            dtype=self.dtype, attn_implementation='sdpa').to(device)
        if adapter_path is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, str(Path(adapter_path).resolve()), local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)

    def vision_features(self, grid):
        """Mean-pool frozen vision+connector tokens; never invoke the language model."""
        from PIL import Image
        image = Image.fromarray(grid[:, :, ::-1].copy())
        inputs = self.processor.image_processor(images=[image], return_tensors='pt').to(
            self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            tokens = self.model.get_image_features(
                pixel_values=inputs['pixel_values'],
                pixel_attention_mask=inputs.get('pixel_attention_mask'))
            return tokens.float().mean(dim=(0, 1)).cpu().numpy()

    def infer(self, grid, context):
        from PIL import Image
        prompt = build_prompt(context)
        image = Image.fromarray(grid[:, :, ::-1].copy())
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': image}, {'type': 'text', 'text': prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors='pt').to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        return PlainTextObservation(self.processor.decode(
            generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))
