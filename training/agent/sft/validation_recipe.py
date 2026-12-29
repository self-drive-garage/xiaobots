"""Use the same validation loader before and during fine-tuning."""

import math

from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM


class ValidationRecipe(FinetuneRecipeForVLM):
    def _run_validation_loader(self, *, step=None):
        metrics = super()._run_validation_loader(step=step)
        # NeMo buffers 100 records by default. Expose each result while the run is live.
        self.metric_logger_valid.flush()
        loss = metrics.get("val_loss", math.nan)
        if not math.isfinite(loss) or loss < 0:
            raise ValueError("Missing or invalid validation loss")
        return metrics

    def run_train_validation_loop(self):
        # The pinned NeMo recipe restores train mode and logs zero-based steps.
        self._run_validation_loader(step=-1)
        return super().run_train_validation_loop()
