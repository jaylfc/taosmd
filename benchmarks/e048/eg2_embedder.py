import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_ID = "onnx-community/embeddinggemma-2-ONNX"
REVISION = "daa72c51243991dfcaf9f9137d2c573d8f7790c0"
IMAGE_TOKEN_ID = 258880
QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: none | text: "

# image_token_budget values the EmbeddingGemma-2 ONNX graph accepts.
# Any other value is rejected by the graph; never fall back silently.
ALLOWED_IMAGE_TOKEN_BUDGETS = (70, 140, 280, 1120)


def build_text_model_feeds(proc_out: dict, vision_session, image_token_budget: int | None = None) -> dict:
    feeds = {
        "input_ids": proc_out["input_ids"].astype(np.int64),
        "attention_mask": proc_out["attention_mask"].astype(np.int64),
    }

    if "pixel_values" in proc_out:
        if vision_session is None:
            raise ValueError("pixel_values present but vision_session is None")
        pixel_values = proc_out["pixel_values"].astype(np.float32)
        pixel_position_ids = proc_out["image_position_ids"].astype(np.int64)
        image_features = vision_session.run(
            ["image_features"],
            {"pixel_values": pixel_values, "pixel_position_ids": pixel_position_ids},
        )[0]
        n_placeholders = int((feeds["input_ids"] == IMAGE_TOKEN_ID).sum())
        if image_features.shape[0] != n_placeholders:
            budget_detail = (
                f" (image_token_budget={image_token_budget})"
                if image_token_budget is not None
                else ""
            )
            raise ValueError(
                f"image_features rows {image_features.shape[0]} != placeholder count {n_placeholders}{budget_detail}"
            )
        feeds["image_features"] = image_features.astype(np.float32)
    else:
        feeds["image_features"] = np.zeros((0, 512), dtype=np.float32)

    feeds["video_features"] = np.zeros((0, 512), dtype=np.float32)
    feeds["audio_features"] = np.zeros((0, 512), dtype=np.float32)

    return feeds


class EG2Embedder:
    def __init__(
        self,
        model_dir: str,
        variant: str = "",
        providers: list[str] | None = None,
        load_vision: bool = True,
        image_token_budget: int = 280,
    ):
        if image_token_budget not in ALLOWED_IMAGE_TOKEN_BUDGETS:
            raise ValueError(
                f"Invalid image_token_budget {image_token_budget!r}; "
                f"allowed values are {list(ALLOWED_IMAGE_TOKEN_BUDGETS)}"
            )
        self.image_token_budget = image_token_budget
        self.model_dir = Path(model_dir)
        self.variant = variant
        self.providers = providers or ["CPUExecutionProvider"]
        self.load_vision = load_vision

        import onnxruntime as ort

        model_path = self.model_dir / "onnx" / f"model{variant}.onnx"
        self.text_session = ort.InferenceSession(str(model_path), providers=self.providers)

        if load_vision:
            vision_path = self.model_dir / "onnx" / f"vision_encoder{variant}.onnx"
            self.vision_session = ort.InferenceSession(str(vision_path), providers=self.providers)
        else:
            self.vision_session = None

        from transformers import AutoProcessor

        self.processor = AutoProcessor.from_pretrained(str(self.model_dir), revision=REVISION)

    def embed_texts(self, texts: list[str], kind: str = "query") -> np.ndarray:
        if kind == "query":
            prefixed = [QUERY_PREFIX + t for t in texts]
        elif kind == "document":
            prefixed = [DOC_PREFIX + t for t in texts]
        else:
            raise ValueError(f"Unknown kind: {kind}")

        proc_out = self.processor(text=prefixed, return_tensors="np", image_token_budget=self.image_token_budget)
        feeds = build_text_model_feeds(proc_out, self.vision_session, image_token_budget=self.image_token_budget)
        outputs = self.text_session.run(["sentence_embedding"], feeds)[0]
        norms = np.linalg.norm(outputs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (outputs / norms).astype(np.float32)

    def embed_images(self, images: list) -> np.ndarray:
        embeddings = []
        for img in images:
            proc_out = self.processor(text=None, images=[[img]], return_tensors="np", image_token_budget=self.image_token_budget)
            feeds = build_text_model_feeds(proc_out, self.vision_session)
            outputs = self.text_session.run(["sentence_embedding"], feeds)[0]
            embeddings.append(outputs[0])
        arr = np.stack(embeddings, axis=0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (arr / norms).astype(np.float32)

    def model_files(self) -> dict[str, str]:
        files = {}
        expected = [
            f"onnx/model{self.variant}.onnx",
            f"onnx/model{self.variant}.onnx_data",
        ]
        if self.load_vision:
            expected += [
                f"onnx/vision_encoder{self.variant}.onnx",
                f"onnx/vision_encoder{self.variant}.onnx_data",
            ]
        for rel_path in expected:
            f = self.model_dir / rel_path
            if f.exists():
                h = hashlib.sha256()
                with f.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
                files[rel_path] = h.hexdigest()
        return files


class MediaEmbedder(Protocol):
    name: str
    modality: str

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...
    def embed_items(self, paths: list[str]) -> np.ndarray: ...
    def provenance(self) -> dict: ...


class EG2ImageEmbedder:
    modality = "image"

    def __init__(
        self,
        model_dir: str,
        variant: str = "",
        providers: list[str] | None = None,
        image_token_budget: int = 280,
    ):
        self.embedder = EG2Embedder(
            model_dir,
            variant=variant,
            providers=providers,
            load_vision=True,
            image_token_budget=image_token_budget,
        )

    @property
    def name(self) -> str:
        variant_suffix = self.embedder.variant.lstrip("_") or "fp32"
        return f"eg2-{variant_suffix}-image"

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.embedder.embed_texts(texts, kind="query")

    def embed_items(self, paths: list[str]) -> np.ndarray:
        from PIL import Image
        images = [Image.open(p).convert("RGB") for p in paths]
        return self.embedder.embed_images(images)

    def provenance(self) -> dict:
        import onnxruntime
        exec_provider = self.embedder.text_session.get_providers()[0]
        dtype = "fp32" if self.embedder.variant == "" else self.embedder.variant.lstrip("_")
        return {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "model_files": self.embedder.model_files(),
            "runtime": "onnxruntime",
            "runtime_version": onnxruntime.__version__,
            "execution_provider": exec_provider,
            "dtype": dtype,
            "image_token_budget": self.embedder.image_token_budget,
        }
