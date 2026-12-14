"""Canonical V13 architecture: V12 MINT QK/SwiGLU/bias backbone with ESMC untied output head.

Activate pllm; USE_TF=0 python -B -m pytest /project_c20250601/251105016/project/dllm_test/scripts/tests/immune_llada/test_v13_versions.py -q
Preserves V12 untouched for existing checkpoints; V13 replaces the final LayerNorm with
ESMC's bias-free LayerNorm and replaces the tied RoBERTa head with ESMC's untied 4-layer
RegressionHead (Linear -> GELU -> LayerNorm -> Linear).
"""
from copy import deepcopy

from torch import nn

from ..v3.vocabulary import make_tokenizer
from .v10_airgen_qk_swiglu_bias import AirGenQKSwiGLUBiasBackbone
from .v12_airgen import (
    INPUT_FEATURES,
    MODEL_SIZES,
    OBJECTIVE,
    OPTIONS as V12_OPTIONS,
    RECIPE as V12_RECIPE,
    V12Collator,
    V12Model,
    corrupt,
    model_dimensions,
    parameter_count as _v12_parameter_count,
    swiglu_hidden_size,
)

MODEL_VERSION = 'V13'
ARCHITECTURE = 'airgen_mint_v13'
SCHEMA = 'immune.fixed_chain.v13_airgen.v1'
OPTIONS = dict(
    V12_OPTIONS,
    architecture=ARCHITECTURE,
    model_version=MODEL_VERSION,
    output_adapter='esmc_untied_lm_head; bias_free_final_layer_norm; unchanged_vocabulary_mask',
)
RECIPE = deepcopy(V12_RECIPE)

V13Collator = V12Collator


def parameter_count(config):
    """Exact V13 parameter contract with ESMC bias-free final norm and untied lm_head."""
    vocabulary = make_tokenizer(config.ablation).vocab_size
    return _v12_parameter_count(config) + (vocabulary - 1) * config.d_model


class V13ESMCOutputBackbone(AirGenQKSwiGLUBiasBackbone):
    """MINT QK/SwiGLU/bias blocks with ESMC bias-free final norm and untied lm_head."""

    def __init__(self, config, vocabulary_size, pad_id):
        super().__init__(config, vocabulary_size, pad_id)
        self.transformer['ln_f'] = nn.LayerNorm(config.d_model, bias=False)
        del self.lm_dense, self.lm_norm, self.lm_bias
        self.lm_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, vocabulary_size),
        )

    def logits(self, hidden):
        return self.lm_head(hidden)


class V13Model(V12Model):
    """V12 MINT backbone with ESMC-style bias-free final norm and untied output head."""

    architecture = ARCHITECTURE
    schema = SCHEMA
    architecture_options = OPTIONS
    backbone_class = V13ESMCOutputBackbone
    recipe = RECIPE


def components(family_spec=None):
    if family_spec is not None:
        raise ValueError('V13 has no family prediction')
    return V13Collator, V13Model, corrupt, RECIPE
