import json
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch
from PIL import Image
from adenoma_agent.mucosa_extractor import MucosaExtractorConfig, run_mucosa_extractor


def feature_fixture(tmp_path):
    wsi=tmp_path/'case.png';Image.new('RGB',(2048,2048),'white').save(wsi)
    root=tmp_path/'features';folder=root/'yx/adenoma_yx_features_uni/h5_files';folder.mkdir(parents=True)
    with h5py.File(folder/'case.h5','w') as h:
        h['coords']=np.array([[0,0],[512,0],[1024,0]])
        h['features']=np.array([[2,0],[0,2],[1,1]],dtype=np.float32)
    weights=torch.zeros(9,2);weights[6,0]=5;weights[8,1]=5
    checkpoint=tmp_path/'probe.pt'
    torch.save(dict(pca_mu=torch.zeros(2),pca_W=torch.eye(2),state_dict=dict(weight=weights,bias=torch.zeros(9))),checkpoint)
    return wsi,root,checkpoint


def test_saved_features_generate_maps_without_patch_io_or_http(tmp_path):
    wsi,root,checkpoint=feature_fixture(tmp_path);out=tmp_path/'result'
    config=MucosaExtractorConfig(uni_feature_root=root,prismnet_path=checkpoint,base_magnification=40,write_overlays=True)
    with patch('adenoma_agent.mucosa_extractor._build_tiles_from_wsi',side_effect=AssertionError('No cropping')), \
         patch('adenoma_agent.wsi.WSIReader.read_region',side_effect=AssertionError('Metadata only')), \
         patch('requests.post',side_effect=AssertionError('No service')), \
         patch('PIL.Image.Image.save',side_effect=AssertionError('No PNG')):
        result=run_mucosa_extractor(wsi_paths=[wsi],output_dir=out,config=config)
    assert result['input']['mode']=='external_uni_features'
    assert result['input']['patch_images_generated'] is False
    assert result['model']['encoder_executed'] is False
    assert result['counts']['valid_tiles']==3 and result['counts']['errors']==0
    assert result['config']['source_stride_px'] is None
    assert result['config']['min_tissue_coverage'] is None
    tiles=[json.loads(x) for x in (out/'tile_index.jsonl').read_text().splitlines()]
    assert [r['level0_bbox'] for r in tiles]==[[0,0,512,512],[512,0,1024,512],[1024,0,1536,512]]
    assert tiles[0]['raw_prediction']['NORM']>0.99
    assert tiles[1]['raw_prediction']['TUM']>0.99
    assert all(r['tissue_coverage'] is None for r in tiles)
    assert not list(out.rglob('*.png'))
    assert Path(result['slides'][0]['maps']).exists()
    assert (out/'five_x_patch_manifest.jsonl').exists()
    assert config.write_overlays is True


def test_cached_feature_missing_does_not_fallback_to_images(tmp_path):
    wsi,root,checkpoint=feature_fixture(tmp_path)
    (root/'yx/adenoma_yx_features_uni/h5_files/case.h5').unlink()
    import pytest
    with patch('adenoma_agent.mucosa_extractor._build_tiles_from_wsi',side_effect=AssertionError('No fallback')):
        with pytest.raises(FileNotFoundError):
            run_mucosa_extractor(wsi_paths=[wsi],output_dir=tmp_path/'result',
                config=MucosaExtractorConfig(uni_feature_root=root,prismnet_path=checkpoint,base_magnification=40))


def test_hp_source_uses_hp_h5_and_preserves_stored_coords(tmp_path):
    import shutil
    from types import SimpleNamespace
    from adenoma_agent.mucosa_extractor import _load_uni_feature_inputs
    _,root,checkpoint=feature_fixture(tmp_path)
    folder=root/'hp/adenoma_hp_features_uni_20x/h5_files';folder.mkdir(parents=True)
    shutil.copy2(root/'yx/adenoma_yx_features_uni/h5_files/case.h5',folder/'case.h5')
    with h5py.File(folder/'case.h5','a') as h:h['coords'][0]=[33,65]
    reader=SimpleNamespace(require_physical_metadata=lambda:None,dimensions=(2048,2048),base_magnification=40,
        base_magnification_source='fixture',mpp_x=.25,mpp_y=.25,mpp_source='fixture',backend_name='pyisyntax')
    with patch('adenoma_agent.mucosa_extractor.WSIReader') as mock_reader:
        mock_reader.return_value.__enter__.return_value=reader
        rows,predictions,planned=_load_uni_feature_inputs(tmp_path/'case.isyntax',
            MucosaExtractorConfig(uni_feature_root=root,prismnet_path=checkpoint))
    assert rows[0]['level0_bbox']==[33,65,545,577]
    assert rows[0]['crop_provenance']['crop_generated'] is False
    assert planned['uni_feature_path']==str(folder/'case.h5')
    assert len(predictions)==3
