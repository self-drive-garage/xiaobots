"""Use the same validation loader before and during fine-tuning."""

from nemo_automodel.recipes.vlm.finetune import FinetuneRecipeForVLM

from check_tokens import check_metrics


class ValidationRecipe(FinetuneRecipeForVLM):
    def log_val_metrics(self, log_data):
        # This hook sees globally reduced counts on every rank, before the
        # parent logs on rank zero and returns only val_loss to the scheduler.
        check_metrics(log_data.metrics, log_data.step)
        super().log_val_metrics(log_data)
        self.metric_logger_valid.flush()

    def _run_validation_loader(self, *, step=None):
        metrics = super()._run_validation_loader(step=step)
        if "val_loss" not in metrics:
            raise ValueError("Missing validation loss")
        return metrics

    def run_train_validation_loop(self):
        # The pinned NeMo recipe restores train mode and logs zero-based steps.
        self._run_validation_loader(step=-1)
        return super().run_train_validation_loop()
