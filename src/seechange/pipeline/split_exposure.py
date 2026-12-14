from models.exposure import Exposure
from models.image import Image

from pipeline.processobject import ProcessObject
from pipeline.parameters import Parameters
from pipeline.pipeline import Pipeline

from seechange.util.util import NotDefined, is_actual_iterable
from seechange.util.logger import SCLogger


class ParsExposureSplitter( Parameters ):
    def __init__( self, **kwargs ):
        super().__init__()

        self.deep_copy = self.add_par(
            name = 'deep_copy',
            default = True,
            par_types = bool,
            docstring = ( "When passing multiple section_ids, make deep copies of most pipeline "
                          "properties for the returned pipeline.  (See keep_products below.)" ),
            # Should we make this critical?  Probably not... but going to, so that if it turns
            #   out there is some subtle bug that crops up from doing deep vs. shallow
            #   copies, we can test it by running different provenances.
            critical = False
        )

        self.keep_status = self.add_par(
            name = 'keep_status',
            default = True,
            par_types = bool,
            docstring = "When passing multiple section_ids, keep the existing status properties.",
            critical = False
        )

        self.keep_products = self.add_par(
            name = 'keep_products',
            default = True,
            par_types = bool,
            docstring = "When passing multiple section_ids, keep existing data products.",
            critical = False
        )

        self.deep_copy_products = self.add_par(
            name = 'deep_copy_products',
            default = False,
            par_types = bool,
            docstring = ( "When passing multiple section_ids, make deep copies of the products dictionary? "
                          "Otherwise, copy the dictionary, but don't allocate new memory for all the objects. "
                          "True currently errors out." ),
            critical = False
        )

        self._enforce_new_new_attrs = True
        self.override( kwargs )

    def get_process_name( self ):
        return 'split_exposures'


class ExposureSplitter( ProcessObject ):
    """Extract raw images from an exposure (usually raw, anyway).

    Either sets the 'image' or 'raw_image' entry in the products
    dictionary of the pipeine (if a single section_id is passed), or
    returns a bunch of pipelines that are a copy with the appropriate
    entry in pipeline.products.

    """

    _pars_class = ParsExposureSplitter
    _process_name = 'split_exposure'
    _process_verson = (0, 1, 0)

    def __init__( self, **kwargs ):
        super().__init__( **kwargs )


    def run( self, section_id, raw=True ):
        """Extract image(s) from exposure.

        Parameters
        ----------
           section_id : str or list of str
              The section ID of the image, *or* a list of same.

           raw : bool, default True
              The extracted image is a raw image

        Returns
        -------
           Image or list of Pipeline

           If section_id is a str, then the returned image is also now
           in self.pipeline.products['raw_image'].

           If section_id is a list, then self.pipeline is not modified, and
           the return value is a list of Self.Pipelines, each of which has
           their 'raw_image' entry in products set (unless raw=False, in
           which case products['image'] is set.  Status fields (like
           runtimes, exceptions) are deep copied, as are properties
           holding provenances.  The products property of the self.pipeline
           is copied, but *not* deepcopied (so the actual product
           objects are the same, it's just the dictionary that's
           copied).

        """

        if ( ( 'exposure' not in self.pipeline.products ) or
             ( not isinstance( self.pipeline.products['exposure'], Exposure ) )
            ):
            raise RuntimeError( "self.pipeline must have Exposure in products['exposure']" )

        improp = 'raw_image' if raw else 'image'

        if is_actual_iterable( section_id ):
            SCLogger.info( f"Exposure splitter extracting {len(section_id)} images." )
            pips = [ self.pipeline.copy( deep=self.pars.deep_copy,
                                         keep_status=self.pars.keep_status,
                                         keep_products=self.pars.keep_products,
                                         deep_copy_products=self.pars.deep_copy_procuts )
                     for i in section_id ]
            for secid, pip in zip( section_id, pips ):
                pip.products[improp] = Image.from_exposure( self.pipeline.products['exposure'], secid )

            return pips

        else:
            if ( ( improp in self.pipeline.products ) and ( self.pipeline.products[improp] is not None ) and
                 ( self.pipeline.products[improp] != NotDefined ) ):
                if self.pipeline.products[improp].section_id != section_id:
                    raise ValueError( f"Ran ExposureSplitter with section_id={section_id} on a pipeline "
                                      f"that already had an image with section_id "
                                      f"{self.pipeline.products[improp].section_id}" )
                return self.pipeline.products[ improp ]
            else:
                SCLogger.info( f"Exposure splitter exracting section {section_id}")
                self.pipeline.products[ improp ] = Image.from_exposure( self.pipeline.products['exposure'], section_id )
                return self.pipeline.products[ improp ]
