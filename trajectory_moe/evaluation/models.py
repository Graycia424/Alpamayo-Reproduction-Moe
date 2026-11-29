"""Load the project's checkpoints with a consistent attention backend."""


def load_model(model_class, checkpoint, dtype, *, vlm_dir=None, **kwargs):
    config_kwargs = {"attn_implementation": "sdpa"}
    if vlm_dir is not None:
        config_kwargs["vlm_name_or_path"] = str(vlm_dir)
    config = model_class.config_class.from_pretrained(str(checkpoint), **config_kwargs)
    return model_class.from_pretrained(str(checkpoint), dtype=dtype, config=config, **kwargs)
