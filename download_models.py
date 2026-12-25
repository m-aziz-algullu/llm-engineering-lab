"""Yeni kurulumda yalnızca iki modelin gerekli dosyalarını indirir."""

from pathlib import Path
from urllib.request import urlretrieve

for model in ["all-MiniLM-L6-v2", "paraphrase-multilingual-MiniLM-L12-v2"]:
    for file in ["tokenizer.json", "onnx/model_quantized.onnx"]:
        target = Path("models") / "Xenova" / model / file
        if target.exists() and target.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".part")
        print(model, file)
        urlretrieve(
            f"https://huggingface.co/Xenova/{model}/resolve/main/{file}", temporary
        )
        temporary.replace(target)
