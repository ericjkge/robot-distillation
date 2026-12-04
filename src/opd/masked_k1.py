"""verl's k1 distillation loss with the tokens the student did not generate (simulator text, image placeholders) set to
zero before the policy-gradient arithmetic: the teacher's log-probability of an image placeholder can be -inf, and an
infinite advantage times the policy ratio makes the backward pass NaN even where the final reduction masks the loss.
The generated tokens' penalties are unchanged. Imported through VERL_USE_EXTERNAL_MODULES (scripts/distill.sh), it
replaces "k1" in verl's loss registry. From Sophie's 9B run (its restart patch)."""

from verl.trainer.distillation import losses


def masked_k1(config, distillation_config, model_output, data):
    penalty, metrics = losses.compute_distillation_loss_reverse_kl_estimator(
        config, distillation_config, model_output, data
    )
    generated = data["response_mask"].bool()
    if generated.is_nested:
        generated = generated.to_padded_tensor(False)
    return penalty.masked_fill(~generated, 0.0), metrics


losses.DISTILLATION_LOSS_REGISTRY["k1"] = masked_k1
