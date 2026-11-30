from models.exposure import Exposure
from models.calibrator_set import CalibratorSet
from models.image import Image
from models.source_list import SourceList
from models.background import Background
from models.psf import PSF
from models.world_coordinates import WorldCoordinates
from models.zero_point import ZeroPoint

from pipeline.pipeline import Pipeline, ParsPipeline
from pipeline.split_exposure import ExposureSplitter
from pipeline.secure_calibrator import CalibratorSecurer
from pipeline.preprocessing import Preprocessor
from pipeline.detection import Detector
from pipeline.astro_cal import AstroCalibrator
from pipeline.photo_cal import PhotCalibrator


# WARNING:
# Right now, to actually use this, you will have to
#   pass _step_kwargs={ 'split_exposure': {'section_id': <secid>} } to the run()
#   method, so it knows which chip to pull out of
#   the exposure.  Think about if there's a better way.


class ParsImageReductionPipeline( ParsPipeline ):
    def __init__( self, **kwargs):
        super().__init__()
        self._enforce_no_new_attrs = True
        self.override( kwargs )


class ImageReductionPipeline( Pipeline ):
    _name = "image_reduction"
    _process_name = "image_reduction"
    _pars_class = ParsImageReductionPipeline
    
    _all_steps = [ 'split_exposure', 'secure_calibrators', 'preprocessing', 'extraction', 'astrocal', 'photocal' ]

    _starting_products = { 'exposure': Exposure }

    _process_products = { 'split_exposure': [ (Image, 'raw_image') ],
                          'secure_calibrators': [ (CalibratorSet, 'calibrator_set') ],
                          'preprocessing': [ (Image, 'image') ],
                          'extraction': [ (SourceList, 'sources'),
                                          (Background, 'bg'),
                                          (PSF, 'psf') ],
                          'astrocal': [ (WorldCoordinates, 'wcs') ],
                          'photocal': [ (ZeroPoint, 'zp') ],
                         }

    # For processes that don't show up in the list, Pipeline will use
    #   the key from _process_products.
    _product_provenance_processes = { 'bg': None,
                                      'psf': None,
                                     }

    _product_upstreams = { 'raw_image': [ 'exposure' ],
                           'calibrator_set': [],
                           'image': [ 'raw_image', 'calibrator_set' ],
                           'sources': [ 'image' ],
                           'bg': [ 'sources' ],
                           'psf': [ 'sources' ],
                           'wcs': [ 'sources' ],
                           'zp': [ 'wcs' ],
                          }

    _process_classes = { 'split_exposure': ExposureSplitter,
                         'secure_calibrators': CalibratorSecurer,
                         'preprocessing': Preprocessor,
                         'extraction': Detector,
                         'astrocal': AstroCalibrator,
                         'photocal': PhotCalibrator,
                        }
