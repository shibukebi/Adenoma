"""Isolation and classification tests for the experiment, no model calls."""
import json
from types import SimpleNamespace as NS
import pytest
from scripts.run_agentflow_dual_narrative import prompts,classify_pair,CATEGORIES,text_flags


def request():
    return NS(target_features=['ectopic_crypt_foci'],primary_roi=NS(scale=20),
        model_input=dict(observation_goal='Evaluate ectopic crypt foci',morphological_definition='Branched crypts above the muscularis mucosae',
            task_requirements={'anatomical_context':'Crypt bases and muscularis mucosae'},context_views=[],
            primary_roi={'image_ref':'/private/C02.png','image_sha256':'private'},ranking='secret',mil_probabilities=[.1,.9]))


def test_neutral_has_no_task_hint_or_audit_identity_and_common_system():
    result=prompts(request());a=json.dumps(result['neutral']);b=json.dumps(result['guided'])
    assert result['neutral']['system']==result['guided']['system']
    for term in ('ectopic','crypt','muscularis','observation_goal','morphological_definition','target_features','C02','/private','image_sha256','ranking','mil_probabilities'):
        assert term not in a
    assert '20' in a and 'ectopic_crypt_foci' in b and 'muscularis' in b
    assert '/private' not in b and 'ranking' not in b


def state(status,coverage='covered'):
    return dict(status='validated',targets=[dict(coverage=coverage,status=status)])


@pytest.mark.parametrize('a,b,expected',[
    (state('present'),state('present'),'both_present'),
    (state(None,'not_covered'),state('present'),'neutral_not_covered_guided_present'),
    (state('present'),state('absent'),'explicit_conflict'),
    (state(None,'not_covered'),state('uncertain'),'both_uncovered_or_indeterminate'),
    (dict(status='failed'),state('present'),'not_comparable_failure'),
    (state('present'),state(None,'not_covered'),'neutral_present_guided_not_covered'),
    (state('uncertain'),state('present'),'other_status_difference')])
def test_pair_categories_do_not_promote_uncovered_to_negative(a,b,expected):
    assert classify_pair(a,b)==expected and expected in CATEGORIES


def test_flags_are_text_flags_and_not_image_verification():
    value=text_flags('This is an adenoma in the whole slide.')
    assert value['diagnostic_or_action_text'] and value['possible_scope_expansion']
    assert value['unsourced_image_judgment_validation']=='unavailable'
