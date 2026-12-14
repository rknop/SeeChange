import io
import textwrap
import argparse
import multiprocessing
import contextlib
from concurrent.futures import as_completed
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from psycopg import sql

from seechange.util.config import Config
from seechange.util.logger import SCLogger
from seechange.util.radec import ra_cross_zero_avgra
from seechange.models.base import PGDB
from seechange.models.world_coordinates import WorldCoordinates
from seechange.models.zero_point import ZeroPoint
from seechange.models.image import Image
from seechange.models.exposure import Exposure
from seechange.models.reference import Reference
from seechange.pipeline.ref_maker import RefMaker


# This magic was suggested by Claude to deal with picking a giant self.
#   I'm using fork in multiprocessing so I really only need to pipe around
#   the reference to self, not the whole damn thing pickled.
#   (All those Image, WorldCoordinates, and ZeroPoint objects add up!)
# I am feeling increasingly obsolete
# I fear for the future
_by_ref_registry = {}


def _lookup_by_ref( key ):
    return _by_ref_registry[ key ]


class RefIdentifier:
    # More of the Claude magic
    def __reduce_ex__( self, protocol ):
        if _by_ref_registry.get( id(self) ) is self:
            return ( _lookup_by_ref, ( id(self), ) )
        return super().__reduce_ex__( protocol )


    @contextlib.contextmanager
    def pickle_by_reference( self ):
        _by_ref_registry[ id(self) ] = self
        try:
            yield
        finally:
            del _by_ref_registry[ id(self) ]


    def __init__( self, mjd0, mjd1, provtag=None, overlapfrac=None, refset=None, no_make_refset=None, numprocs=16 ):
        cfg = Config.get()
        self.provtag = provtag if provtag is not None else cfg.value('pipeline.provenance_tag')
        self.overlapfrac  = overlapfrac if overlapfrac is not None else cfg.value('subtraction.reference.min_overlap')
        self.refset = refset if refset is not None else cfg.value('subtraction.refset')
        self.numprocs = numprocs
        self.mjd0 = mjd0
        self.mjd1 = mjd1

        kwargs = { 'maker': { 'name': refset } }
        if no_make_refset is not None:
            kwargs['maker'].update( { 'ignore_config_use_config_from_refset': no_make_refset,
                                      'refset_must_already_exist': no_make_refset } )
        self.refmaker = RefMaker( **kwargs )
        self.refmaker.make_refset()
        SCLogger.info( f"Using refset {self.refmaker.pars.name} with "
                       f"reference provenance id {self.refmaker.ref_prov.id}" )


    def check_overlap( self, dex0 ):
        wcs0 = self.wcses[ dex0 ]
        mooch_target = None
        for dex1 in range( dex0 ):
            wcs1 = self.wcses[ dex1 ]
            # Plausibility cut so we don't do the full mechanism of get_overlap_frac most of the time
            dec0 = ( wcs0.good_mindec + wcs0.good_maxdec ) / 2.
            dec1 = ( wcs1.good_mindec + wcs1.good_maxdec ) / 2.
            # TODO, make this cutoff configurable!  1. is chosen because it's 3600 pixels on LS4
            if np.fabs( dec0 - dec1 ) > 1.:
                continue
            avgdec = ( dec0 + dec1 ) / 2.
            one = 1. / np.cos( avgdec * np.pi / 180. )
            ra0 = ra_cross_zero_avgra( wcs0.good_minra, wcs0.good_maxra )
            ra1 = ra_cross_zero_avgra( wcs1.good_minra, wcs1.good_maxra )
            if not ( ( ( ra0 < one or ra0 > 360-one ) and ( ra1 < one or ra1 > 360-one ) )
                     or
                     ( np.fabs( ra0 - ra1 ) <= one )
                    ):
                continue

            if WorldCoordinates.get_overlap_frac( wcs0, wcs1 ) > self.overlapfrac:
                mooch_target = dex1
                break

        return mooch_target


    def chooser( self, dex ):
        SCLogger.multiprocessing_replace()
        SCLogger.set_level( 'INFO' )
        img = self.imgs[ dex ]
        SCLogger.debug( "Looking for existing references..." )
        refs, refimgs = Reference.get_references( image=img,
                                                  filter=img.filter,
                                                  instrument=img.instrument,
                                                  refset=self.refset,
                                                  overlapfrac=self.overlapfrac )
        if len(refs) > 0:
            SCLogger.debug( "...done, found an existing ref." )
            return (dex, 2)
        else:
            SCLogger.debug( "Looking for images to sum into a ref..." )
            ( images, match_pos,
              match_count ) = self.refmaker.choose_reference_images_to_coadd( img.id,
                                                                              self.zpprovid,
                                                                              img.filter,
                                                                              log_to_info=False )
            if images is None:
                SCLogger.debug( "...done, can't build a ref." )
                return (dex, 0)
            else:
                SCLogger.debug( "...done, found images to build a ref." )
                return (dex, 1)

    @staticmethod
    def create_image( kwargs ):
        return Image.create( **kwargs )

    @staticmethod
    def create_wcs( kwargs ):
        return WorldCoordinates.create( **kwargs )

    @staticmethod
    def create_zp( kwargs ):
        return ZeroPoint.create( **kwargs )

    def __call__( self ):
        SCLogger.info( f"Searching for images that might need references with provtag {self.provtag} "
                       f"between mjd {self.mjd0:.2f} and {self.mjd1:.2f}" )

        with PGDB( dictcursor=True ) as pgdb:
            q = sql.SQL( textwrap.dedent(
                """
                SELECT to_jsonb(i) AS img, to_jsonb(w) AS wcs, to_jsonb(z) AS zp
                FROM images i
                INNER JOIN source_lists s ON s.image_id=i._id
                INNER JOIN world_coordinates w ON w.sources_id=s._id
                INNER JOIN zero_points z ON z.wcs_id=w._id
                INNER JOIN provenance_tags t ON t.provenance_id=z.provenance_id
                WHERE i.mjd>={mjd0} AND i.mjd<={mjd1}
                  AND t.tag={provtag}
                """
            ) ).format( mjd0=self.mjd0, mjd1=self.mjd1, provtag=self.provtag )
            rows = pgdb.execute( q )
            # Make sure we don't spend a long time "idle in transaction"
            pgdb.rollback()

        SCLogger.info( f"Found {len(rows)} images, wcsen, zps that want references." )
        if len(rows) == 0:
            return {}, None, None

        chunksize = int( np.ceil( len(rows) / ( self.numprocs * 4 ) ) )

        with self.pickle_by_reference(), ProcessPoolExecutor( max_workers=self.numprocs,
                                                              mp_context=multiprocessing.get_context('fork') ) as pool:
            SCLogger.debug( "...making image objects..." )
            # # TODO : figure out why this takes so long!!!!
            # imgs = [ Image.create( **(row['img']) ) for row in rows ]
            self.imgs = list( pool.map( self.create_image, [ row['img'] for row in rows ], chunksize=chunksize ) )
            # For wcs and zp, multiprocessing doesn't help (and might hurt!)
            #   because the overhead is more than the calculation time.
            SCLogger.debug( "...making wcs objects..." )
            # self.wcses = list( pool.map( self.create_wcs, [ row['wcs'] for row in rows ], chunksize=chunksize ) )
            self.wcses = [ WorldCoordinates.create( **(row['wcs']) ) for row in rows ]
            SCLogger.debug( "...making zp objects..." )
            # self.zps = list( pool.map( self.create_zp, [ row['zp'] for row in rows ], chunksize=chunksize ) )
            self.zps = [ ZeroPoint.create( **(row['zp']) ) for row in rows ]

        self.zpprovid = self.zps[0].provenance_id
        if any( z.provenance_id != self.zpprovid for z in self.zps ):
            raise RuntimeError( "This should never happen." )

        SCLogger.info( "Checking what mooching will be possible... prepare for n²..." )

        # Start a new pool so the forked subprocesses have an updated self with imgs, wcses, and zps in it
        with self.pickle_by_reference(), ProcessPoolExecutor( max_workers=self.numprocs,
                                                              mp_context=multiprocessing.get_context('fork') ) as pool:

            mooch_targets = pool.map( self.check_overlap, range(len(self.imgs)), chunksize=chunksize )
            mooch = {}
            for i, j in enumerate(mooch_targets):
                if i % 100 == 0:
                    SCLogger.info( f"...checked {i} of {len(self.imgs)} so far, found {len(mooch)} mooches..." )
                if j:
                    mooch[i] = j

            SCLogger.info( f"...{len(mooch)} of {len(self.imgs)} images can mooch" )

            SCLogger.info( "Looking for existing and buildable references..." )
            haverefs = set()
            somebodyelseswillbegood = set()
            canbuildrefs = set()
            nope = set()
            chooser_futures = [ pool.submit( self.chooser, i ) for i in range( len(self.imgs) ) ]

            ndid = 0
            for fut in as_completed( chooser_futures ):
                res = fut.result()
                if ndid % 10 == 0: SCLogger.info( f"...did {ndid} of {len(chooser_futures)}, latest = {res[0]}" )
                if res[1] == 2: haverefs.add( res[0] )
                elif res[1] == 1: canbuildrefs.add( res[0] )
                else: nope.add( res[0] )
                ndid += 1

            for i, mooch_target in mooch.items():
                if ( ( mooch_target is not None ) and ( ( mooch_target in haverefs ) or
                                                        ( mooch_target in canbuildrefs ) ) ):
                    somebodyelseswillbegood.add( i )
                    if i in haverefs:
                        haverefs.remove( i )
                    if i in canbuildrefs:
                        canbuildrefs.remove( i )
                    if i in nope:
                        nope.remove( i )

            SCLogger.info( "Grouping by exposure..." )

            # Group by exposure
            exposures = {}
            for i, img in enumerate( self.imgs ):
                if img.exposure_id not in exposures:
                    exp = Exposure.get_by_id( img.exposure_id )
                    exposures[img.exposure_id] = { 'identifier': exp.origin_identifier,
                                                   'filepath': exp.filepath,
                                                   'haverefs': [],
                                                   'other': [],
                                                   'canbuild': [],
                                                   'nope': [] }
                for which, collection in zip( ['haverefs', 'other', 'canbuild', 'nope'],
                                              [haverefs, somebodyelseswillbegood, canbuildrefs, nope] ):
                    if i in collection:
                        exposures[img.exposure_id][which].append( img )

            return exposures, self.refmaker, self.zpprovid


def main():
    cfg = Config.get()

    parser = argparse.ArgumentParser( 'identify_refs_to_build.py' )
    parser.add_argument( 'mjd0', type=float, help="Lowest mjd of images for which we want references." )
    parser.add_argument( 'mjd1', type=float, help="Highest mjd of images for which we want references." )
    parser.add_argument( '-p', '--prov', default=cfg.value( 'pipeline.provenance_tag' ),
                         help=( f"Provenance tag of images/wcses/zps to look for; defaults to config value of "
                                f"pipeline.provenance_tag ({cfg.value('pipeline.provenance_tag')})" ) )
    parser.add_argument( '-o', '--overlapfrac', default=cfg.value( 'subtraction.reference.min_overlap' ),
                         help=( f"Fraction of area that an existing ref must overlap an image for it to be "
                                f"considered a good reference for that image.  *Also* the overlap fraction "
                                f"for two images to decide if they can share the same newly-built reference."
                                f"Defaults to config value of subtraction.reference.min_overlap "
                                f"({cfg.value('subtraction.reference.min_overlap')})" ) )
    parser.add_argument( '-r', '--refset', default=cfg.value( "subtraction.refset" ),
                         help=( f"The reset to search for existing references in.  Defaults to config value of "
                                f"subtraction.refset ({cfg.value('subtraction.refset')})" ) )
    parser.add_argument( '--no-make-refset',
                         default=cfg.value( "referencing.maker.ignore_config_use_config_from_refset"),
                         help=( f"Don't make a new refset, only use a pre-existing one, and use the config from "
                                f"that pre-existing refset even if the rest of refmaker config conflicts with it.  "
                                f"Defaults to what is set in config "
                                f"referencing.maker.ignore_config_use_config_from_refset "
                                f"({cfg.value('referencing.maker.ignore_config_use_config_from_refset')})" ) )
    parser.add_argument( '-w', '--write-builder-script', default=None,
                         help=( "If given, write a bash script that will run the ref maker for exposures that have "
                                "refs that can be built." ) )
    parser.add_argument( '-m', '--max-no-hope', type=int, default=99999,
                         help=( "Ignored if --write-builder-script is not given.  If not all chips can have "
                                "references made, don't includ exposures that have more than this many chips "
                                "that can't get a reference.  The default is a big enough number that it should "
                                "always build references where possible, unless somebody builds a "
                                "megachip array." ) )
    parser.add_argument( '-n', '--numprocs', type=int, default=64,
                         help="Number of processes to run in multprocessing sections" )
    parser.add_argument( '-v', '--verbose', action='store_true', default=False,
                         help="Show DEBUG log messages (default: just show INFO)" )
    args = parser.parse_args()

    SCLogger.setLevel( "DEBUG" if args.verbose else "INFO" )

    ider = RefIdentifier( args.mjd0, args.mjd1, provtag=args.prov,
                          overlapfrac=args.overlapfrac, refset=args.refset,
                          no_make_refset=args.no_make_refset,
                          numprocs=args.numprocs )
    exposures, refmaker, zpprovid = ider()

    exporder = list( exposures.keys() )
    exporder.sort( key=lambda x: exposures[x]['filepath'] )
    nimgs = 0
    nhaveref = 0
    ncanbuild = 0
    nother = 0
    nnope = 0

    strio = io.StringIO()
    for expdex in exporder:
        exp = exposures[expdex]
        strio.write( f"{exp['filepath']:48s} : {len(exp['haverefs']):2d} existing, "
                     f"{len(exp['canbuild']):2d} can be built, {len(exp['other']):2d} can mooch, "
                     f"{len(exp['nope']):2d} no hope.\n" )
        nimgs += len(exp['haverefs']) + len(exp['canbuild']) + len(exp['other']) + len(exp['nope'])
        nhaveref += len(exp['haverefs'])
        ncanbuild += len(exp['canbuild'])
        nother += len(exp['other'])
        nnope += len(exp['nope'])
    SCLogger.info( f"Status of exposures:\n{strio.getvalue()}" )

    SCLogger.info( textwrap.dedent(
        f"""\
        Summary: refset is {refmaker.pars.name} ({refmaker.pars.description}), prov. id {refmaker.ref_prov.id}
                 Found {nimgs} new images in {len(exposures)} exposures.
                 {nhaveref} images have pre-existing refs.
                 {ncanbuild} references identified to be built, which will serve for {ncanbuild+nother} images.
                 {nnope} can't get a ref.
        """
    ) )

    if args.write_builder_script is not None:
        with open( args.write_builder_script, 'w' ) as ofp:
            ofp.write( "#!/bin/bash\n\n" )
            for expdex in exporder:
                expinfo = exposures[expdex]
                if len(expinfo['nope']) <= args.max_no_hope:
                    for img in expinfo['canbuild']:
                        ofp.write( f"python /seechange/pipeline/ref_maker.py -i {img.filepath} -f {img.filter} "
                                   f"-z {zpprovid}\n" )


# ======================================================================
if __name__ == "__main__":
    main()
