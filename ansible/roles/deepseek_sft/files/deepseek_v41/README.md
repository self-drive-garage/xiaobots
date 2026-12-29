# Vendored DeepSeek V4.1 native implementation

These three files are unmodified from `malaiwah/transformers` at commit
`62d7ebd` (the reviewed DeepSeek V4.1 implementation, PR #48721). Public
Transformers releases, including 5.27.1, and the pinned SGLang image do not yet
register `deepseek_v41`, so `native_fit.py` dynamically loads this directory as
`transformers.models.deepseek_v41` and instantiates its config/model directly.

- `__init__.py`: SHA256 `f06a66958e90ba22db3155059d0974a567fae726d9e59f21be0e12c9c37fb3c0`
- `configuration_deepseek_v41.py`: SHA256 `ffccc1a2ae35f850577b9308396da307553d722b0586adec1c82d6deab27143d`
- `modeling_deepseek_v41.py`: SHA256 `d6291be970cdf3ef0316569286f7a346d0f2c3d7671b4f1125b8cd193d4cfbe3`

Source directory:

```text
https://github.com/malaiwah/transformers/tree/62d7ebd/src/transformers/models/deepseek_v41
```

The files retain their Apache License 2.0 headers; `LICENSE` is the upstream
license text. No training behavior from this package is modified here: the
LoRA/dense selection, streamed expert backend, data supervision, and candidate
publication live in `../native_fit.py` and `../native_training.py`.
