import tempfile
import unittest
from pathlib import Path
from PIL import Image
from adenoma_agent.agentflow.contracts.domain import ROICandidate
from adenoma_agent.agentflow.stages.stage3_retrieval.cropper import WSIROICropperV2, ROIPreparer
from adenoma_agent.agentflow.stages.stage4_description.conch_zero_shot_all_patches.conch import build_conch_patch_rows

class GlobalCropTest(unittest.TestCase):
    def test_explicit_2p5x_context_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'slide.png'
            Image.new('RGB',(2048,2048),(150,80,130)).save(path)
            cropper=WSIROICropperV2(path,'case',mpp=(.25,.25),base_magnification=40,output_pixels=256)
            source=ROICandidate('roi','slide',(0,0,2048,2048),5.,'source',(),('MorphologyReviewer',),1.,1.,.1,source_patch_ids=('patch',))
            try:
                row,=build_conch_patch_rows((source,),ROIPreparer(cropper,root),crop_magnification=2.5)
                self.assertIsNone(row['preparation_failure'])
                self.assertEqual(row['level0_bbox'],[-1024,-1024,3072,3072])
                self.assertEqual(row['crop_registration']['actual_context_mpp'],[4.,4.])
                self.assertEqual(row['crop_registration']['centre_error_level0'],[0.,0.])
                with Image.open(row['image_path']) as image:
                    self.assertEqual(image.size,(256,256))
                    self.assertEqual(image.getpixel((0,0)),(255,255,255))
                    self.assertEqual(image.getpixel((128,128)),(150,80,130))
                    self.assertNotIn((0,255,255),image.getdata())
            finally: cropper.close()

    def test_global_grid_uses_wsi_origin_and_stride_instead_of_source_centers(self):
        import numpy as np
        from types import SimpleNamespace
        from adenoma_agent.agentflow.stages.stage3_retrieval.global_grid import build_global_grid_rows
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'slide.png'
            Image.new('RGB',(4096,2048),(150,80,130)).save(path)
            np.savez(root/'maps.npz',mucosa_candidate_mask=np.ones((16,32),dtype=np.uint8))
            extraction=SimpleNamespace(mask_references={'maps_npz':str(root/'maps.npz')},
                mask_coordinate_metadata={'level0_window':[0,0,4096,2048],'mask_downsample':128})
            cropper=WSIROICropperV2(path,'case',mpp=(.25,.25),base_magnification=40)
            source=ROICandidate('old','slide',(1024,1024,3072,3072),5.,'source',(),('MorphologyReviewer',),1.,1.,.1,source_patch_ids=('old',))
            try:
                rows=build_global_grid_rows([source],ROIPreparer(cropper,root),extraction=extraction,scope={'kind':'case'})
                self.assertEqual([r['level0_bbox'] for r in rows],[[0,0,2048,2048],[2048,0,4096,2048]])
                self.assertTrue(all(r['mucosa_coverage']==1. for r in rows))
                self.assertTrue(all(r['preparation_failure'] is None for r in rows))
                for row in rows:
                    with Image.open(row['image_path']) as image:
                        self.assertEqual(image.size,(256,256))
                self.assertFalse(rows.coverage['grid_overlap'])
                self.assertEqual(rows.coverage['grid_magnification'],5.)
                self.assertEqual(rows.coverage['grid_stride_level0'],[2048,2048])
                for row in rows:
                    self.assertEqual(row['magnification'],5.)
                    self.assertEqual(row['crop_registration']['actual_context_mpp'],[2.,2.])
                    self.assertIn('__5x__',row['patch_id'])
                mask=np.ones((16,32),dtype=np.uint8);mask[:,16:]=0
                np.savez(root/'maps.npz',mucosa_candidate_mask=mask)
                filtered=build_global_grid_rows([source],ROIPreparer(cropper,root),extraction=extraction,scope={'kind':'case'})
                self.assertEqual(len(filtered),1)
                self.assertEqual(filtered.coverage['qc_excluded_count'],1)
            finally:cropper.close()
