import torch
from flashcart.calculators import FlashCartCalculator

def load_flashcart(model_path, **kwargs):
    args = dict(
        checkpoint=model_path,
        **kwargs
    )
    if torch.cuda.is_available():
        args["device"] = "cuda"
        args["compile_fullgraph"] = True
        args["compile_mode"] = "max-autotune"
    else:
        print("Flashcart: No acceleration hardware found, using default settings.")
    return FlashCartCalculator(**args)

