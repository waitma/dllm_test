"""Select explicitly versioned BERT objectives; run test_full_token_mlm.py.

Legacy plans default to AA-only. Full-token plans must name their objective.
"""


def components(objective="receptor_aa", family_spec=None, architecture=None):
    if architecture is not None:
        from dllm.pipelines.immune_llada.fixed_chain.v14_2 import (
            BERT_ARCHITECTURE as V142_BERT_ARCHITECTURE,
            BERT_OBJECTIVE as V142_BERT_OBJECTIVE,
            bert_components as v142_bert_components,
        )
        if architecture == V142_BERT_ARCHITECTURE and objective == V142_BERT_OBJECTIVE:
            return v142_bert_components(family_spec)
        from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
            BERT_ARCHITECTURE as V141_BERT_ARCHITECTURE,
            BERT_OBJECTIVE as V141_BERT_OBJECTIVE,
            bert_components as v141_bert_components,
        )
        if architecture == V141_BERT_ARCHITECTURE and objective == V141_BERT_OBJECTIVE:
            return v141_bert_components(family_spec)
        from dllm.pipelines.immune_llada.fixed_chain.v14_bert import (
            ARCHITECTURE as V14_BERT_ARCHITECTURE, OBJECTIVE as V14_BERT_OBJECTIVE, components as v14_bert_components)
        if architecture == V14_BERT_ARCHITECTURE and objective == V14_BERT_OBJECTIVE:
            return v14_bert_components(family_spec)
        from dllm.pipelines.immune_llada.fixed_chain.v13_airgen import (
            ARCHITECTURE as V13_ARCHITECTURE, OBJECTIVE as V13_OBJECTIVE, components as v13_components)
        if architecture == V13_ARCHITECTURE and objective == V13_OBJECTIVE:
            return v13_components(family_spec)
        from dllm.pipelines.immune_llada.fixed_chain.v12_airgen import (
            ARCHITECTURE as V12_ARCHITECTURE, OBJECTIVE as V12_OBJECTIVE, components as v12_components)
        if architecture == V12_ARCHITECTURE and objective == V12_OBJECTIVE:
            return v12_components(family_spec)
        from dllm.pipelines.immune_llada.fixed_chain.v10_airgen import ARCHITECTURE, OBJECTIVE, components as v10_components
        from dllm.pipelines.immune_llada.fixed_chain.v10_airgen_qk_swiglu_bias import (
            ARCHITECTURE as QK_ARCHITECTURE, OBJECTIVE as QK_OBJECTIVE, components as qk_components)
        if architecture == QK_ARCHITECTURE and objective == QK_OBJECTIVE:
            return qk_components(family_spec)
        if objective == OBJECTIVE:
            if architecture == ARCHITECTURE:
                return v10_components(family_spec)
        raise ValueError('Unknown BERT architecture/objective combination')
    if objective == 'binding_mlm_nonbinding_relation_only_vhh_v_family_label_independent':
        from functools import partial
        from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Collator, V9Model, corrupt, RECIPE
        if family_spec is None:
            return V9Collator, V9Model, corrupt, RECIPE
        return partial(V9Collator, family_spec=family_spec), partial(V9Model, family_spec=family_spec), corrupt, RECIPE
    if objective == 'binding_mlm_nonbinding_relation_only_vhh_v_family':
        from functools import partial
        from dllm.pipelines.immune_llada.fixed_chain.v_family import VFamilyCollator, VFamilyModel, corrupt, RECIPE
        if family_spec is None:
            return VFamilyCollator, VFamilyModel, corrupt, RECIPE
        return partial(VFamilyCollator, family_spec=family_spec), partial(VFamilyModel, family_spec=family_spec), corrupt, RECIPE
    if objective == "binding_mlm_nonbinding_relation_only_vhh":
        from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import (
            VHHUnbindingCollator, VHHUnbindingModel, corrupt, RECIPE)
        return VHHUnbindingCollator, VHHUnbindingModel, corrupt, RECIPE
    if objective == "binding_mlm_nonbinding_relation_only":
        from dllm.pipelines.immune_llada.fixed_chain.unbinding_mlm import (
            UnbindingMLMCollator, UnbindingMLMModel, corrupt, RECIPE)
        return UnbindingMLMCollator, UnbindingMLMModel, corrupt, RECIPE
    if objective == "receptor_aa":
        from dllm.pipelines.immune_llada.fixed_chain.mlm import (
            BertMLMCollator, BertMLMModel, corrupt, RECIPE)
        return BertMLMCollator, BertMLMModel, corrupt, RECIPE
    if objective == "all_observed_tokens":
        from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import (
            FullTokenMLMCollator, FullTokenMLMModel, corrupt, RECIPE)
        return FullTokenMLMCollator, FullTokenMLMModel, corrupt, RECIPE
    raise ValueError("Unknown BERT objective: " + objective)


def for_model(model):
    from dllm.pipelines.immune_llada.fixed_chain.v10_airgen import V10Model, OBJECTIVE
    if isinstance(model, V10Model):
        return components(model.objective, getattr(model, 'family_spec', None), model.variant)
    from dllm.pipelines.immune_llada.fixed_chain.v9_bert import V9Model, OBJECTIVE as V9_OBJECTIVE
    if isinstance(model, V9Model):
        return components(V9_OBJECTIVE, model.family_spec)
    from dllm.pipelines.immune_llada.fixed_chain.v_family import VFamilyModel, OBJECTIVE as FAMILY_OBJECTIVE
    if isinstance(model, VFamilyModel):
        return components(FAMILY_OBJECTIVE, model.family_spec)
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import VHHUnbindingModel, OBJECTIVE as VHH_OBJECTIVE
    if isinstance(model, VHHUnbindingModel):
        return components(VHH_OBJECTIVE)
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_mlm import UnbindingMLMModel, OBJECTIVE
    if isinstance(model, UnbindingMLMModel):
        return components(OBJECTIVE)
    from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import FullTokenMLMModel
    return components("all_observed_tokens" if isinstance(model, FullTokenMLMModel) else "receptor_aa")
