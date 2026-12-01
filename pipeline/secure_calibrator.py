raise NotImplementedError( "Deprecated.  Already." )

# from models.instrument import Instrument
# from models.provenance import Provenance
# from models.calibrator_set import CalibratorSet

# from pipeline.processobject import ProcessObject
# from pipeline.parameters import Parameters


# class ParsCalibratorSecurer( Parameters ):
#     def __init__( self, **kwargs ):
#         super().__init__()

#         self.add_par( name='instrument',
#                       default=None,
#                       par_types= (str, None),
#                       docstring='The name of the instrument.',
#                       critical=True
#                      )

#         self.add_par( name='calibs_required',
#                       default=[ 'zero', 'flat' ],
#                       par_types= (list, None),
#                       docstring=( "Calibrator files required.  A list of strings from 'zero', 'dark', "
#                                   "'linearity', 'flat', 'fringe', 'illumination'.  If None, get any "
#                                   "CalibratorSet with the right provenance.  If not None, at least these "
#                                   "calibrators must be included." ),
#                       critical=True
#                      )

#         self.add_par( name='calibset_provid',
#                       default=None,
#                       par_types=str,
#                       docstring=( "The provenance id of the CalibratorSet to find.  Must supply either this "
#                                   "or calibset_provtag" ),
#                       critical=True )

#         self.add_par( name='calibset_provtag',
#                       default=None,
#                       par_types=str,
#                       docstring=( "The provenance tag of the CalibratorSet to find.  Ignored if calibset_provid "
#                                   "is not None." ),
#                       critical=False
#                      )

#         self.add_par( name='calibset_process',
#                       default='secure_calibrators',
#                       par_types=str,
#                       docstring="The process to use with calibset_provtag",
#                       critical=False
#                      )


#         for which in [ 'zero', 'dark', 'linearity', 'flat', 'fringe', 'illumination' ]:
#             self.add_par( name=f"{which}_image_provenance_id",
#                           default=None,
#                           par_types= (str, None),
#                           docstring=f"The provenance id for {which} images",
#                           critical=True
#                          )



#         self._enforce_no_new_attrs = True
#         self.override( kwargs )

#     def get_process_name( self ):
#         return 'secure_calibrators'


# class CalibratorSecurer( ProcessObject ):
#     """A class that secures calibrators for a pipeline.

#     A pipeline that calls this must have properties section_id, filter,
#     and mjd.

#     Most of the work is actually done inside Instrument and CalibratorSet.

#     Will always insert rows into the database unless do_not_insert is passed to run().

#     """

#     _pars_class = ParsCalibratorSecurer
#     _process_name = 'secure_calibrators'

#     def __init__( self, **kwargs ):
#         super().__init__( **kwargs )

#         # Update the calibset_provid parameter
#         if self.pars.calibset_provid is None:
#             prov = Provenance.get_for_tag( self.pars.calibset_provtag, process=self.pars.calibset_process )
#             if prov is None:
#                 raise RuntimeError( f"Failed to find provenance with provtag {self.pars.calibset_provtag} "
#                                     f"and process {self.pars.calibset_process}" )
#             self.pars.calibset_provid = prov.id


#     def run( self, pipeline, do_not_insert=False ):
#         if self.pars.instrument is None:
#             raise ValueError( "Must give instrument name." )



#         instrument = Instrument.get_instrument_instance( self.pars.instrument )

#         return instrument.preprocessing_calibset( self.pars.calibset_provid,
#                                                   self.pars.calibs_required,
#                                                   section_id=pipeline.section_id,
#                                                   filter=pipeline.filter,
#                                                   mjd=pipeline.mjd,
#                                                   do_not_insert=do_not_insert )
