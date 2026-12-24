"""Both entry points implement the same linear exact-latest normalization."""
from dataclasses import replace
import math
import random
import pytest
from adenoma_agent.agentflow.contracts.domain import EvidenceRecord
from adenoma_agent.agentflow.stages.stage5_evidence.normalization import EvidenceNormalizer
from adenoma_agent.agentflow.stages.stage5_evidence.normalization_indexed import IndexedEvidenceNormalizer


def row(i,box=(0,0,10,10),feature='basal_crypt_dilation',status='present',metadata=None):
    return EvidenceRecord('E'+str(i),'case','reviewer_evidence',feature,status,1.,'FixtureReviewer','fixture',
                          roi_id='R'+str(i),quality=1.,value=.3 if status=='measurement' else None,feature_evaluability='adequate',level0_bbox=box,metadata=metadata or {})


def equal(records,threshold=.5):
    old=EvidenceNormalizer(threshold);new=IndexedEvidenceNormalizer(threshold)
    try:expected=old.normalize(records)
    except Exception as error:
        with pytest.raises(type(error),match=None) as caught:new.normalize(records)
        assert str(caught.value)==str(error)
    else:assert new.normalize(records)==expected


@pytest.mark.parametrize('threshold',[.00001,.1,.5,.8,1.,1.01,0.,-.1,float('nan'),None])
def test_randomized_rectangles_groups_statuses_and_order(threshold):
    rng=random.Random(20261210)
    for trial in range(20):
        records=[]
        for i in range(40):
            x=rng.randrange(0,30);y=rng.randrange(0,30)
            box=(x,y,x+rng.randrange(1,20),y+rng.randrange(1,20))
            metadata={'evidence_group':rng.choice(['subtype_evidence','dysplasia_evidence'])}
            records.append(row(i,box,'feature_'+str(rng.randrange(3)),rng.choice(['present','absent','measurement']),metadata))
        rng.shuffle(records)
        equal(records,threshold)


def test_duplicates_corrections_exclusion_and_independence_are_unchanged():
    a=row('a');b=replace(a,evidence_id='Eb');c=row('c',metadata={'independence':.2})
    correction=replace(row('fix'),correction_of_evidence_id=a.evidence_id)
    rejected=row('reject',metadata={'review_status':'rejected'})
    equal([a,b,c,correction,rejected])
    equal([a,replace(a,value=.3),c])
    equal([row('bad',metadata={'independence':float('nan')})])


@pytest.mark.parametrize('box',[(),(0,0,0,10),(0,0,10,0),(10,10,0,0),(0,0,10,10),(10,0,20,10),(float('nan'),0,10,10),(0,0,float('inf'),10)])
def test_geometry_and_fallback_boundaries(box):
    a=row('a');b=row('b')
    object.__setattr__(b,'level0_bbox',box)
    equal([a,b])


def test_dense_fallback_preserves_relation_order(monkeypatch):
    import adenoma_agent.agentflow.stages.stage5_evidence.normalization_indexed as indexed
    equal([row(i,box=(i%3,0,20,20)) for i in range(30)])


def test_large_nonoverlap_grid_has_no_candidates_without_reading_assets(monkeypatch):
    import adenoma_agent.agentflow.stages.stage5_evidence.normalization_indexed as indexed
    records=[row(i,box=((i%200)*10,(i//200)*10,(i%200)*10+10,(i//200)*10+10)) for i in range(5000)]
    result=indexed.IndexedEvidenceNormalizer().normalize(records)
    assert len(result.records)==5000 and result.relations==()
    assert set(result.independence.values())=={1.}
