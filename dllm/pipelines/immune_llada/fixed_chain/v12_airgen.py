"""Canonical V12 architecture identity for the changes made on 2026-11-09.

Activate pllm; USE_TF=0 python -B -m pytest scripts/tests/immune_llada/test_v12_versions.py -q
Reuses the verified implementation without changing its numerical computation.
Historical V10 schemas and frozen source bundles keep their original identities.
Current data is independently V10. Native VNAR keeps its original IMGT bins;
its private reader view uses the existing single-domain slot and masks CDR1/3.
"""
from copy import deepcopy

from ..data.records import BioSeqRecord
from ..release_versions import MODEL_VERSION, MODEL_ARCHITECTURE, MODEL_CHECKPOINT_SCHEMA
from .region_mlm import annotate_regions
from .v10_airgen_qk_swiglu_bias import (
    INPUT_FEATURES, OBJECTIVE, RECIPE as IMPLEMENTATION_RECIPE, OPTIONS as IMPLEMENTATION_OPTIONS,
    V10Collator, V10QKSwiGLUBiasModel, corrupt, parameter_count, swiglu_hidden_size,
)

ARCHITECTURE = MODEL_ARCHITECTURE
SCHEMA = MODEL_CHECKPOINT_SCHEMA
OPTIONS = dict(IMPLEMENTATION_OPTIONS, architecture=ARCHITECTURE, model_version=MODEL_VERSION)
RECIPE = deepcopy(IMPLEMENTATION_RECIPE)
RECIPE['region_corruption'].update(
    population='one_fully_observed_CDR1_2_3_on_H_L_VHH_TCRalpha_TCRbeta; native_VNAR_CDR1_3_only',
    annotation='all_seven_fields_concatenate_exactly_to_sequence; native_VNAR_CDR2_bin_may_be_empty_or_nonempty_but_never_span_selected; other_regions_nonempty; cumulative_offsets; no_substring_guess')
RECIPE['vnar_layout'] = 'qualified_native_VNAR_reader_view; existing_nb_role3_first_slot; preserve_all_observed_residues_and_numbering_bins; span_CDR1_3_only; no_binding_label'

# Size is independent of architecture/schema and is serialized in every checkpoint.
MODEL_SIZES = {
    '77m': dict(d_model=1280, n_layers=3, n_heads=20, mlp_hidden_size=3584),
    '300m': dict(d_model=1280, n_layers=12, n_heads=20, mlp_hidden_size=3584),
}


def model_dimensions(size='77m'):
    if size not in MODEL_SIZES:
        raise ValueError('Unknown V12 model size: ' + str(size))
    return dict(MODEL_SIZES[size])


class V12Collator(V10Collator):
    """Read native VNAR numbering bins without imposing an empty-CDR2 contract."""

    def row(self, item):
        record = BioSeqRecord.from_prepared_dict(item) if isinstance(item, dict) else item
        vnar = 'nanobody_vnar' in record.chain_roles
        if vnar:
            # The data release pins this adapter's SHA; keep it unchanged.
            from scripts.research.immune_v10_data import reader_view
            record = reader_view(record)
        row = super().row(record)
        if vnar:
            annotate_regions(row, record, self.tokenizer, enabled=self.mode == 'train', vnar=True)
        return row


class V12Model(V10QKSwiGLUBiasModel):
    """Same verified MINT computation, explicitly saved and loaded as model V12."""
    architecture = ARCHITECTURE
    schema = SCHEMA
    architecture_options = OPTIONS
    recipe = RECIPE


def components(family_spec=None):
    if family_spec is not None:
        raise ValueError('V12 has no family prediction')
    return V12Collator, V12Model, corrupt, RECIPE
