"""Frozen Kandinsky 2.2 image components and matched projected CLIP space."""
import torch

ENCODER_ID = "kandinsky-community/kandinsky-2-2-prior"
DECODER_ID = "kandinsky-community/kandinsky-2-2-decoder"


class ImageEncoder:
    def __init__(self, device):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

        self.model = CLIPVisionModelWithProjection.from_pretrained(
            ENCODER_ID, subfolder="image_encoder"
        ).eval().requires_grad_(False).to(device)
        self.processor = CLIPImageProcessor.from_pretrained(ENCODER_ID, subfolder="image_processor")
        self.device = device

    @torch.inference_mode()
    def __call__(self, images):
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        return self.model(pixel_values=pixels).image_embeds.float()

    @torch.inference_mode()
    def empty_embedding(self):
        size = self.model.config.image_size
        pixels = torch.zeros((1, 3, size, size), device=self.device)
        return self.model(pixel_values=pixels).image_embeds.float()
