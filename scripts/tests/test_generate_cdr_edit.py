"""Activate pllm; python -m pytest -q /project_c20250601/251105016/project/dllm_test/scripts/tests/test_generate_cdr_edit.py."""
import pytest

from scripts.downstream.generate_cdr_edit import normalize


def test_target_letters_are_hidden_before_collation():
    row=dict(heavy='ACDXXGHIK',light='ACDEFG',targets=[dict(chain='heavy',start=3,end=5,name='H3')])
    altered={**row,'heavy':'ACDLMGHIK'}
    a,b=normalize([row,altered],167,135)
    assert a['placeholder']==b['placeholder']
    assert a['placeholder']['heavy']=='ACDAAGHIK'


@pytest.mark.parametrize('target',[
    dict(chain='heavy',start=-1,end=2),dict(chain='light',start=0,end=7),
    dict(chain='heavy',start=2,end=2),dict(chain='heavy',start=True,end=2)])
def test_invalid_spans_rejected(target):
    with pytest.raises(ValueError):normalize([dict(heavy='ACDEFG',light='ACD',targets=[target])],167,135)


def test_overlap_rejected():
    row=dict(heavy='ACDEFG',targets=[dict(chain='heavy',start=1,end=3),dict(chain='heavy',start=2,end=4)])
    with pytest.raises(ValueError,match='Overlapping'):normalize([row],167,135)
