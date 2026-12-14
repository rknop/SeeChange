import pytest
import uuid
import time
import types
import numbers
from multiprocessing import Process

import numpy as np
import pandas
import psycopg
from psycopg import sql
import psycopg.errors
import sqlalchemy as sa

from models.base import SmartSession, PsycopgConnection, PGDB
from models.provenance import Provenance
from models.image import Image
from models.zero_point import ZeroPoint
from models.object import Object, ObjectLegacySurveyMatch, ObjectGaiaMatch
from models.measurements import Measurements, MeasurementSet
from models.deepscore import DeepScore, DeepScoreSet
from util.util import asUUID
from pipeline.catalog_tools import fetch_gaia_dr3_excerpt


@pytest.fixture( scope="module" )
def associate_measurements_kwargs( test_config ):
    return { 'liumatch_radius': test_config.value( 'measuring.liumatch_radius' ),
             'liumatch_server': test_config.value( 'measuring.liumatch_server' ),
             'gaiamatch_radius': test_config.value( 'measuring.gaiamatch_radius' )
            }


def test_object_creation():
    ra = 7.01241
    dec = -42.96943
    obj = Object(ra=ra, dec=dec, is_test=True, is_bad=False)

    try:
        with pytest.raises( psycopg.errors.NotNullViolation, match='null value in column "name"' ):
            obj.insert()

        obj.name = "foo"
        obj.insert()

        assert obj._id is not None

        with SmartSession() as session:
            obj2 = session.scalars(sa.select(Object).where(Object._id == obj.id)).first()
            assert obj2.ra == ra
            assert obj2.dec == dec
            assert obj2.name is not None
            assert obj2.name == obj.name

    finally:
        if obj._id is not None:
            with PsycopgConnection() as conn:
                cursor = conn.cursor()
                cursor.execute( "DELETE FROM objects WHERE _id=%(id)s", { 'id': obj._id } )
                conn.commit()


def test_generate_names():
    ra0 = 87.5873836658953
    dec0 = 72.93697309565587
    try:
        # make sure that things in the year range 3500 aren't in the object_name_max_used table
        with PsycopgConnection() as conn:
            cursor = conn.cursor()
            cursor.execute( "SELECT * FROM object_name_max_used WHERE year>=2090 AND year<3600" )
            rows = cursor.fetchall()
            if len(rows) > 0:
                raise RuntimeError( "object_name_max_used table has rows in the range [3500,3600). "
                                    "This shouldn't be.  Make sure another test isn't doing this." )

        names = Object.generate_names( number=3, year=2090, formatstr="test_gen_name%y%a", nocommit=False )
        assert names == [ "test_gen_name90a", "test_gen_name90b", "test_gen_name90c" ]
        names = Object.generate_names( number=3, year=2091, formatstr="test_gen_name%y%a", nocommit=False )
        assert names == [ "test_gen_name91a", "test_gen_name91b", "test_gen_name91c" ]
        names = Object.generate_names( number=3, year=2091, formatstr="test_gen_name%Y%a", nocommit=False )
        assert names == [ "test_gen_name2091d", "test_gen_name2091e", "test_gen_name2091f" ]
        names = Object.generate_names( number=3, year=2091, formatstr="test_gen_name%Y%a", nocommit=False )
        assert names == [ "test_gen_name2091g", "test_gen_name2091h", "test_gen_name2091i" ]
        names = Object.generate_names( number=3, year=2091, formatstr="test_gen_name%Y_%n", nocommit=False )
        assert names == [ "test_gen_name2091_9", "test_gen_name2091_10", "test_gen_name2091_11" ]
        names = Object.generate_names( number=1, year=3502, formatstr="test_gen_name%Y%A", nocommit=False )
        assert names == [ "test_gen_name3502A" ]

        names = Object.generate_names( number=26**3 + 26**2 + 26 + 1, year=3503,
                                       formatstr="test_gen_name%Y%a", nocommit=False )
        assert names[0] == "test_gen_name3503a"
        assert names[25] == "test_gen_name3503z"
        assert names[1*26 + 0] == "test_gen_name3503aa"
        assert names[1*26 + 25] == "test_gen_name3503az"
        assert names[2*26 + 0] == "test_gen_name3503ba"
        assert names[26*26 + 25] == "test_gen_name3503zz"
        assert names[1*(26**2) + 1*26 + 0] == "test_gen_name3503aaa"
        assert names[26*(26**2) + 1*26 + 0] ==  "test_gen_name3503zaa"
        assert names[26*(26**2) + 26*26 + 25] == "test_gen_name3503zzz"
        assert names[1*(26**3) + 1*(26**2) + 1*26 + 0] == "test_gen_name3503aaaa"

        names = Object.generate_names( number=1, year=3503, month=6, day=26, formatstr="test_gen_names_%Y_%m_%d" )
        assert names == [ 'test_gen_names_3503_06_26' ]

        names = Object.generate_names( number=1, ra=ra0, dec=dec0, formatstr="test_gen_names_%R_%D" )
        assert names == [ 'test_gen_names_087.5874_+72.9370' ]

        names = Object.generate_names( number=2, formatstr="test_gen_name_%l%l", seed=42 )
        assert names == [ 'test_gen_name_cu', 'test_gen_name_rl' ]

        names = Object.generate_names( number=2, formatstr="test_gen_name_%Y_%a_%%", year=3505, nocommit=False )
        assert names == [ "test_gen_name_3505_a_%", "test_gen_name_3505_b_%" ]

        # Test name collisions
        with pytest.raises( ValueError, match=( r"Newly generated names contain duplicates: "
                                                r"\['test_gen_names', 'test_gen_names'\]" ) ):
            names = Object.generate_names( number=2, formatstr="test_gen_names", verifyunique=True )

        objobj = Object( name="test_gen_names", ra=ra0, dec=dec0, is_bad=False )
        objobj.calculate_coordinates()
        objobj.insert()

        with pytest.raises( ValueError, match=( r"1 of 1 newly generated names already exist in the database: "
                                                r"\['test_gen_names'\]" ) ):
            names = Object.generate_names( number=1, formatstr="test_gen_names", verifyunique=True )

        with pytest.raises( ValueError, match="1 of 1 newly generated names already exist in the database: " ):
            for i in range(27):
                names = Object.generate_names( number=1, formatstr="test_gen_names_%Y_%l",
                                               year=3504, verifyunique=True )
                objobj = Object( name=names[0], ra=ra0+i*0.01, dec=dec0+i*0.01, is_bad=False )
                objobj.calculate_coordinates()
                objobj.insert()

        with pytest.raises( ValueError, match="Newly generated names contain duplicates: " ):
            names = Object.generate_names( number=27, formatstr="test_gen_name_%Y_%l", year=3505, verifyunique=True )

        # TODO: test more failures?

    finally:
        with PsycopgConnection() as conn:
            cursor = conn.cursor()
            cursor.execute( "DELETE FROM object_name_max_used WHERE year>=2090 AND year<3600" )
            cursor.execute( "DELETE FROM objects WHERE name LIKE 'test_gen_name%'" )
            conn.commit()


def test_generate_names_race_condition( associate_measurements_kwargs ):
    # If this ra and dec is used in any other test
    #   and they leave behind an object, it will
    #   break this test, and also that object
    #   will get deleted by cleanup of this test.
    ra = 154.4032444540051
    dec = -15.32714749020748
    measur = Measurements( ra=ra, dec=dec  )

    def associator( testsleep=None ):
        with PsycopgConnection() as conn:
            # testsleep sleeps just before the commit, so that we can target the race condition
            #   by calling two associates in a row.  Table locking should save us.
            #   (I have verified that in fact the
            #     assert newnobj == orignobj + 1
            #   below fails if the table lock is commented out; there are two new objects in that case.)
            Object.associate_measurements( [ measur ], year=2025, connection=conn, testsleep=testsleep,
                                           **associate_measurements_kwargs )

    # ...first, let's just make sure the associator works (because it didn't for a while)
    #    (and clean up when done)...
    try:
        with PGDB() as pgdb:
            orignobj = pgdb.execute( "SELECT COUNT(*) FROM objects" )[0][0][0]
        associator()
        with PGDB() as pgdb:
            nobj = pgdb.execute( "SELECT COUNT(*) FROM objects" )[0][0][0]
            assert nobj == orignobj + 1
    finally:
        with PGDB() as pgdb:
            pgdb.execute( sql.SQL( "DELETE FROM objects WHERE q3c_radial_query(ra,dec,{ra},{dec},1./3600.)" )
                          .format( ra=ra, dec=dec ) )
            pgdb.commit()

    try:
        # Count how many objects there are before we begin
        with PsycopgConnection() as conn:
            cursor = conn.cursor()
            cursor.execute( "SELECT COUNT(*) FROM objects" )
            orignobj = cursor.fetchone()[0]

        # Have two different processes try to generate an object at the same time for
        #   a measurement at the same ra/dec.

        p1 = Process( target=associator, kwargs={'testsleep': 1} )
        p2 = Process( target=associator )
        p1.start()
        p2.start()
        p1.join()
        p2.join()

        # Count how many objects there are now
        with PsycopgConnection() as conn:
            cursor = conn.cursor()
            cursor.execute( "SELECT COUNT(*) FROM objects" )
            newnobj = cursor.fetchone()[0]

        # Only one object should have been created by the two processes.
        assert newnobj == orignobj + 1

    finally:
        # Delete the objects we created
        with PsycopgConnection() as conn:
            cursor = conn.cursor()
            cursor.execute( "DELETE FROM objects WHERE q3c_radial_query(ra, dec, %(ra)s, %(dec)s, 1./3600.)",
                            { "ra": ra, "dec": dec } )
            conn.commit()


# This next test is a little weird, because the actual stuff
#   that does the work is all in fixtures, and the fixtures do
#   more than that.  But, object/measurement assocation requiers
#   measurements, and measurements reuqire all kinds of previous
#   data products, so we're stuck with either running a lot, or
#   building a giant stack of fake data structures.  We'll run
#   all this stuff off the simulated image, and probe around a bit
#   to see if things look right.
# (This is really sort of a test of the whole pipeline in the
#   oversimplified case of the new images being perfectly aligned with
#   the ref image and having exactly the same seeing.)
#
# TODO : make a test of this where the measurements should match to
#    legacy and/or gaia
def test_associate_measurements( sim_lightcurve_complete_dses_module,
                                 sim_lightcurve_persistent_sources,
                                 sim_lightcurve_image_parameters ):
    _ref, refds, newdses, _pips = sim_lightcurve_complete_dses_module
    sources = sim_lightcurve_persistent_sources

    dses_detected_for_sources = []
    sourceids_for_sources = []
    allsourceids = set()
    # Figure out which of the subtractions detected which of the sources
    # (Ignoring cos(dec) since I know dec is -3.)
    for source in sources:
        thissourceids = set()
        thisdet = []
        for ds in newdses:
            flux = source['maxflux'] * np.exp( -( ds.image.mjd - ( refds.image.mjd + source['mjdmaxoff'] ) )**2
                                               / ( 2 * source['sigmadays']**2 ) )
            found = False
            for meas in ds.measurements:
                if ( ( np.abs( meas.ra - source['ra'] ) < 1./3600. )
                     and ( np.abs( meas.dec - source['dec'] ) < 1./3600. )
                    ):
                    assert asUUID( meas.id ) not in allsourceids
                    thissourceids.add( asUUID( meas.id ) )
                    allsourceids.add( asUUID( meas.id ) )
                    found = True
                    break

            allfound = False
            allfoundmorethanonce = False
            for allmeas in ds.all_measurements:
                if ( ( np.abs( allmeas.ra - source['ra'] ) < 1./3600. )
                     and ( np.abs( allmeas.dec - source['dec'] ) < 1./3600. )
                    ):
                    if allfound:
                        allfoundmorethanonce = True
                    else:
                        foundallmeas = allmeas
                        allfound = True

            # ...should we really check this?  I think it should be true,
            #   but it may be that detection algorithms will detect lots
            #   of crap near, e.g., ringing.
            assert not allfoundmorethanonce

            #  Image FWHM is 2.72 pixels.  That means that the
            #    source is spread over ~23 pixels (for an aperture of r=1FWHM).
            #  Sky noise is about 57 ADU.  So, noise in 1 aperture is about
            #    275 ADU.  A 5σ object is at flux:
            #      f = n sqrt( f/g + s² ) where n
            #    where f is the flux, n is the number of sigma cutoff,
            #    g is the instrument gain (2.0 for DemoInstrument),
            #    and s is the sky noise in the aperture.  Quadraticify,
            #      f = ( n*sqrt( 4g²s² + n² ) + n² ) / 2g
            #    Put in n=5, s=275, g=2, get f = 1381.
            #
            # Determining the actual S/N cutoff of what we should detect
            #   is challenging, because some of the supernovae
            #   are on very bright host galaxies.  Maybe what
            #   I should do is turn off the deletion thresholds,
            #   and then look at is_bad?
            assert found or ( flux < 2000. ) or ( allfound and foundallmeas.is_bad )
            if found:
                thisdet.append( ds )

        dses_detected_for_sources.append( thisdet )
        sourceids_for_sources.append( thissourceids )

    # If Object.associate_measurements worked right, then all of each detection
    #   will be associated with the same object, and that object will not
    #   be associated with anything else.
    # Start by going through sourcesdetected and checking those.

    sourcesobjects = set()
    objsourceids = set()
    with PsycopgConnection() as conn:
        cursor = conn.cursor()
        for i, source in enumerate( sources ):
            cursor.execute( "SELECT _id, name, ra, dec FROM objects "
                            "WHERE q3c_radial_query( ra, dec, %(ra)s, %(dec)s, 1./3600. )",
                            { 'ra': source['ra'], 'dec': source['dec'] } )
            columns = { cursor.description[i][0]: i for i in range(len(cursor.description)) }
            rows = cursor.fetchall()
            assert len(rows) == 1
            objid = rows[0][columns['_id']]
            sourcesobjects.add( objid )

            cursor.execute( "SELECT _id FROM measurements WHERE object_id=%(objid)s", { 'objid': objid } )
            rows = cursor.fetchall()
            assert len(rows) == len( dses_detected_for_sources[i] )
            cursourceids = set( asUUID(r[0]) for r in rows )
            assert cursourceids == sourceids_for_sources[i]
            objsourceids = objsourceids.union( cursourceids )

        assert allsourceids == objsourceids
        assert len( sourcesobjects ) == len( sources )

        # Look at all the other objects and make sure that none of them are associated with
        #   any of our measurements

        cursor.execute( "SELECT _id FROM objects WHERE NOT _id=ANY(%(objids)s)", { 'objids': list(sourcesobjects) } )
        rows = cursor.fetchall()
        assert len( rows ) > 0
        for row in rows:
            cursor.execute( "SELECT _id FROM measurements WHERE object_id=%(objid)s", { 'objid': row[0] } )
            meases = set( r[0] for r in cursor.fetchall() )
            assert len( meases.intersection( objsourceids ) ) == 0


# used by test_get_measurements_for_object
def _compare_dictoflists_to_listofdicts( dictoflists, listofdicts ):
    assert isinstance( dictoflists, dict )
    assert isinstance( listofdicts, list )

    if ( len(listofdicts) ) == 0:
        assert all( v == [] for v in dictoflists.values() )
        return

    assert set( dictoflists.keys() ) == set( listofdicts[0].keys() )
    assert all( set( row.keys() ) == set( listofdicts[0].keys() ) for row in listofdicts )
    assert all( isinstance( v, list ) for v in dictoflists.values() )
    assert all( len(v) == len(listofdicts) for v in dictoflists.values() )

    isfloat = [ c for c in dictoflists.keys() if isinstance( dictoflists[c][0], numbers.Real ) ]
    islist = [ c for c in dictoflists.keys() if isinstance( dictoflists[c][0], list ) ]
    isneither = [ c for c in dictoflists.keys() if c not in isfloat and c not in islist ]

    for col in isfloat:
        assert all( dictoflists[col][i] == pytest.approx(listofdicts[i][col], rel=1e-5)
                    for i in range(len(listofdicts)) )

    for col in islist:
        # ...assuming all lists are lists of floats
        assert all( all( d == pytest.approx(ls, rel=1e-5) for d, ls in zip( dictoflists[col][i], listofdicts[i][col] )
                        ) for i in range(len(listofdicts)) )

    for col in isneither:
        assert all( dictoflists[col][i] == listofdicts[i][col] for i in range(len(listofdicts)) )


# used by test_get_measurements_for_object
def _check_objmeas_dict( row, ds ):
    assert row['mjd'] == pytest.approx( ds.image.mjd, abs=0.0001 )
    assert row['filter'] == ds.image.filter
    assert row['zp'] == pytest.approx( ds.zp.zp, abs=0.0001 )

    meas = [ m for m in ds.measurements
             if row['x'] == pytest.approx( m.x, abs=0.01 )
             and row['y'] == pytest.approx( m.y, abs=0.01 ) ]
    assert len(meas) == 1
    meas = meas[0]

    for col in ( 'gfit_x', 'gfit_y', 'major_width', 'minor_width', 'position_angle', 'negfrac', 'negfluxfrac' ):
        assert getattr( meas, col ) == pytest.approx( row[col], abs=0.01 )

    for col in ( 'ra', 'dec' ):
        assert getattr( meas, col ) == pytest.approx( row[col], abs=0.01/3600. )

    for col in ( 'psf_fit_flags', 'nbadpix', 'is_bad' ):
        assert getattr( meas, col ) == row[col]

    assert row['flux_psf'] == pytest.approx( meas.flux_psf * 10**((31.4-ds.zp.zp)/2.5), rel=1e-5 )
    assert row['flux_psf_err'] == pytest.approx( meas.flux_psf_err * 10**((31.4-ds.zp.zp)/2.5), rel=1e-5 )

    if 'flux_psf_raw' in row:
        assert meas.flux_psf == pytest.approx( row['flux_psf_raw'], rel=1e-5 )
        assert meas.flux_psf_err == pytest.approx( row['flux_psf_raw_err'], rel=1e-5 )

    if 'flux_aper_0' in row:
        assert row['flux_aper_0'] == pytest.approx( meas.flux_apertures[0] *
                                                    10**((31.4-ds.zp.zp-ds.zp.aper_cors[0])/2.5),
                                                    rel=1e-5 )
        assert row['flux_aper_0_err'] == pytest.approx( meas.flux_apertures_err[0] *
                                                        10**((31.4-ds.zp.zp-ds.zp.aper_cors[0])/2.5),
                                                        rel=1e-5 )
        assert row['flux_aper_n'] == pytest.approx( meas.flux_apertures[-1] *
                                                    10**((31.4-ds.zp.zp-ds.zp.aper_cors[-1])/2.5),
                                                    rel=1e-5 )
        assert row['flux_aper_n_err'] == pytest.approx( meas.flux_apertures_err[-1] *
                                                        10**((31.4-ds.zp.zp-ds.zp.aper_cors[-1])/2.5),
                                                        rel=1e-5 )

    if 'flux_apertures_raw' in row:
        assert all( r == pytest.approx( m, rel=1e-5 )
                    for r, m in zip( row['flux_apertures_raw'], meas.flux_apertures ) )
        assert all( r == pytest.approx( m, rel=1e-5 )
                    for r, m in zip( row['flux_apertures_raw_err'], meas.flux_apertures_err ) )
        assert all( r == pytest.approx(d, abs=0.001) for r, d in zip( row['aper_cor_radii'], ds.zp.aper_cor_radii ) )
        assert all( c == pytest.approx(d, abs=0.001) for c, d in zip( row['aper_cors'], ds.zp.aper_cors ) )

    if 'newid' in row:
        assert all( row[col] == val
                    for col, val in zip( ( 'newid', 'newzpid', 'refid', 'refzpid', 'subid', 'warpedrefid' ),
                                         ( ds.image.id, ds.zp.id, ds.ref_image.id, ds.ref_zp.id, ds.sub_image.id,
                                           ds.aligned_ref_image.id ) ) )

    if 'measurements_id' in row:
        assert row['measurements_id'] == meas.id

    if 'rb' in row:
        deepscore = [ d for d in ds.deepscores if d.index_in_sources == meas.index_in_sources ]
        assert len(deepscore) == 1
        deepscore = deepscore[0]
        assert row['rb'] == pytest.approx( deepscore.score, abs=1e-5 )


# This test doesn't really need the "user" fixture, but it's here
#   so that I can run this this test with --trace to load up
#   data and be able to futz around with the webap.
def test_get_measurements_for_object( sim_lightcurve_complete_dses_module,
                                      sim_lightcurve_persistent_sources,
                                      sim_lightcurve_image_parameters,
                                      user ):
    _ref, _refds, newdsen, _pips = sim_lightcurve_complete_dses_module
    measprovid = newdsen[0].measurement_set.provenance_id
    deepprovid = newdsen[0].deepscore_set.provenance_id

    # Get the object of the 3rd injected persistent source
    objobj = Object.at_ra_dec( sim_lightcurve_persistent_sources[2]['ra'],
                               sim_lightcurve_persistent_sources[2]['dec'],
                               1.0 )[0]
    assert objobj.ra == pytest.approx( sim_lightcurve_persistent_sources[2]['ra'], abs=1./3600. )
    assert objobj.dec == pytest.approx( sim_lightcurve_persistent_sources[2]['dec'], abs=1./3600. )

    # Get all measurements for the object; there should be 6, ordered by mjd:

    expected_mjd = np.array(  [  60030.,   60032.,    60037.,    60040.,    60045.,    60055. ] )
    expected_flux = np.array( [1812.000, 1771.457,  1945.257,  2401.779,  2766.181,  2965.043 ] )
    expected_rb = np.array(   [ 0.584    , 0.564    , 0.530    , 0.604    , 0.590    , 0.602 ] )

    # Gonna == floats here because I am foolish
    expected_ds = [ [ newds for newds in newdsen if newds.image.mjd == mjd ][0] for mjd in expected_mjd ]

    # Return objects, no deepprov

    mess = Object.get_measurements_for_object( objobj.id, measprovid, return_format='data_objects' )
    assert set( mess.keys() ) == { 'measurements', 'subim', 'image', 'zp', 'warpedrefim', 'refzp' }
    assert all( len(v) == len( expected_mjd ) for v in mess.values() )
    assert all( i.id == e.image.id for i, e in zip( mess['image'], expected_ds ) )
    assert all( s.id == e.sub_image.id for s, e in zip( mess['subim'], expected_ds ) )
    assert all( z.id == e.zp.id for z, e in zip( mess['zp'], expected_ds ) )
    assert all( w.id == e.aligned_ref_image.id for w, e in zip( mess['warpedrefim'], expected_ds ) )
    assert all( z.id == e.ref_zp.id for z, e in zip( mess['refzp'], expected_ds ) )
    assert all( i.mjd == pytest.approx( e, abs=0.0001 ) for i, e in zip( mess['image'], expected_mjd ) )
    assert all( m.flux_psf == pytest.approx( e, rel=1e-5 ) for m, e in zip( mess['measurements'], expected_flux ) )

    # Return objects with deepprov

    mess = Object.get_measurements_for_object( objobj.id, measprovid, deepprov=deepprovid,
                                               return_format='data_objects' )
    assert set( mess.keys() ) == { 'measurements', 'subim', 'image', 'zp', 'warpedrefim', 'refzp', 'deepscore' }
    assert all( len(v) == len( expected_mjd ) for v in mess.values() )
    assert all( i.id == e.image.id for i, e in zip( mess['image'], expected_ds ) )
    assert all( s.id == e.sub_image.id for s, e in zip( mess['subim'], expected_ds ) )
    assert all( z.id == e.zp.id for z, e in zip( mess['zp'], expected_ds ) )
    assert all( w.id == e.aligned_ref_image.id for w, e in zip( mess['warpedrefim'], expected_ds ) )
    assert all( z.id == e.ref_zp.id for z, e in zip( mess['refzp'], expected_ds ) )
    assert all( i.mjd == pytest.approx( e, abs=0.0001 ) for i, e in zip( mess['image'], expected_mjd ) )
    assert all( m.flux_psf == pytest.approx( e, rel=1e-5 ) for m, e in zip( mess['measurements'], expected_flux ) )
    assert all( d.score == pytest.approx( e, abs=1e-3 ) for d, e in zip( mess['deepscore'], expected_rb ) )

    for filts in ( 'r', ['r'], ['r', 'i'], [], None ):
        mess = Object.get_measurements_for_object( objobj.id, measprovid, return_format='data_objects',
                                                   filters=filts )
        assert len( mess['image'] ) == len( expected_mjd )

    for filts in ( 'i', ['i','z'] ):
        mess = Object.get_measurements_for_object( objobj.id, measprovid, return_format='data_objects',
                                                   filters=filts )
        assert len( mess['image'] ) == 0

    # listofdicts and dictoflists

    argsandkeys = [
        ( {}, set() ),
        ( {'deepprov': deepprovid}, { 'rb' } ),
        ( {'include_apertures': True}, { 'flux_aper_0', 'flux_aper_0_err', 'flux_aper_n', 'flux_aper_n_err' } ),
        ( {'include_apertures': True, 'include_raw': True},
          { 'flux_aper_0', 'flux_aper_0_err', 'flux_aper_n', 'flux_aper_n_err', 'flux_psf_raw', 'flux_psf_raw_err',
            'flux_apertures_raw', 'flux_apertures_raw_err', 'aper_cor_radii', 'aper_cors' } ),
        ( {'include_im_ids': True}, { 'newid', 'newzpid', 'refid', 'refzpid', 'subid', 'warpedrefid' } ),
        ( {'include_meas_ids': True}, { 'measurements_id' } ),
        ( {'include_im_ids': True, 'include_meas_ids': True},
          { 'newid', 'newzpid', 'refid', 'refzpid', 'subid', 'warpedrefid', 'measurements_id' } ),
    ]

    for kwargs, keys in argsandkeys:
        basekeys = { 'mjd', 'filter', 'zp', 'x', 'y', 'gfit_x', 'gfit_y', 'major_width', 'minor_width',
                     'position_angle', 'psf_fit_flags', 'nbadpix', 'negfrac', 'negfluxfrac',
                     'is_bad', 'ra', 'dec', 'flux_psf', 'flux_psf_err' }
        allkeys = basekeys.union( keys )

        listmess = Object.get_measurements_for_object( objobj.id, measprovid, **kwargs, return_format='listofdicts' )
        assert len(listmess) == len(expected_ds)

        for objarg in ( objobj, objobj.id, objobj.name ):
            dictmess = Object.get_measurements_for_object( objarg, measprovid, **kwargs, return_format='dictoflists' )
            _compare_dictoflists_to_listofdicts( dictmess, listmess )
            assert set( dictmess.keys() ) == allkeys
            for row, ds in zip( listmess, expected_ds ):
                _check_objmeas_dict( row, ds )

        # TODO test dataframe return


# This also has a quick test of Object.at_ra_dec
# Interestingly, the function we're testing will have been called
#   in all the fixtures because it's used to generate alerts,
#   which we really don't need for this test, but, eh,
#   it's part of the pipeline, so it's easier to just do it.
def test_get_measurements_et_al( sim_lightcurve_complete_dses_module,
                                 sim_lightcurve_persistent_sources,
                                 sim_lightcurve_image_parameters ):
    _ref, _refds, newdsen, _pips = sim_lightcurve_complete_dses_module
    measprovid = newdsen[0].measurement_set.provenance_id
    deepprovid = newdsen[0].deepscore_set.provenance_id

    # Get the object of the 3rd injected persistent source
    objobj = Object.at_ra_dec( sim_lightcurve_persistent_sources[2]['ra'],
                               sim_lightcurve_persistent_sources[2]['dec'],
                               1.0 )[0]
    assert objobj.ra == pytest.approx( sim_lightcurve_persistent_sources[2]['ra'], abs=1./3600. )
    assert objobj.dec == pytest.approx( sim_lightcurve_persistent_sources[2]['dec'], abs=1./3600. )

    # Get all measurements for the object; there should be 6, ordered by mjd:

    expected_mjd = np.array(  [  60030.,   60032.,    60037.,    60040.,    60045.,    60055. ] )
    expected_flux = np.array( [1812.000, 1771.457,  1945.257,  2401.779,  2766.181,  2965.043 ] )
    expected_rb = np.array(   [ 0.584    , 0.564    , 0.530    , 0.604    , 0.590    , 0.602 ] )

    mess = objobj.get_measurements_et_al( measprovid )
    assert len( mess['measurements'] ) == 6
    assert all( isinstance( m, Measurements ) for m in mess['measurements'] )
    assert all( isinstance( i, Image ) for i in mess['images'] )
    assert all( isinstance( z, ZeroPoint ) for z in mess['zeropoints'] )
    assert all( isinstance( m, MeasurementSet ) for m in mess['measurementsets'] )

    oldmess = mess
    mess = objobj.get_measurements_et_al( measprovid, deepprovid )
    assert len( mess['measurements'] ) == 6
    assert all( isinstance( d, DeepScore ) for d in mess['deepscores'] )
    assert all( isinstance( d, DeepScoreSet ) for d in mess['deepscoresets'] )
    assert all( o.id == m.id for o, m in zip ( oldmess['measurements'], mess['measurements'] ) )
    assert all( o.id == m.id for o, m in zip ( oldmess['measurementsets'], mess['measurementsets'] ) )
    assert all( o.id == m.id for o, m in zip ( oldmess['images'], mess['images'] ) )
    assert all( o.id == m.id for o, m in zip ( oldmess['zeropoints'], mess['zeropoints'] ) )
    mjds = np.array( [ m.mjd for m in mess['images'] ] )
    fluxen = np.array( [ m.flux_psf for m in mess['measurements'] ] )
    rbs = np.array( [ m.score for m in mess['deepscores'] ] )
    assert np.all( np.isclose( mjds, expected_mjd, atol=0.1 ) )
    assert np.all( np.isclose( fluxen, expected_flux, rtol=1e-6 ) )
    assert np.all( np.isclose( rbs, expected_rb, atol=0.001 ) )

    # Try to get everything between mjd 60035 and 60047
    mess = objobj.get_measurements_et_al( measprovid, deepprovid, mjd_min=60035, mjd_max=60047 )
    mjds = np.array( [ m.mjd for m in mess['images'] ] )
    fluxen = np.array( [ m.flux_psf for m in mess['measurements'] ] )
    rbs = np.array( [ m.score for m in mess['deepscores'] ] )
    assert np.all( np.isclose( mjds, expected_mjd[[2,3,4]], atol=0.1 ) )
    assert np.all( np.isclose( fluxen, expected_flux[[2,3,4]], rtol=1e-6 ) )
    assert np.all( np.isclose( rbs, expected_rb[[2,3,4]], atol=0.001 ) )

    # Try doing the same search only using datstrings
    mess = objobj.get_measurements_et_al( measprovid, deepprovid, mjd_min='2023-04-01', mjd_max='2023-04-13' )
    mjds = np.array( [ m.mjd for m in mess['images'] ] )
    fluxen = np.array( [ m.flux_psf for m in mess['measurements'] ] )
    rbs = np.array( [ m.score for m in mess['deepscores'] ] )
    assert np.all( np.isclose( mjds, expected_mjd[[2,3,4]], atol=0.1 ) )
    assert np.all( np.isclose( fluxen, expected_flux[[2,3,4]], rtol=1e-6 ) )
    assert np.all( np.isclose( rbs, expected_rb[[2,3,4]], atol=0.001 ) )

    # Try to get everything with r/b > 0.6
    mess = objobj.get_measurements_et_al( measprovid, deepprovid, min_deepscore=0.6 )
    mjds = np.array( [ m.mjd for m in mess['images'] ] )
    fluxen = np.array( [ m.flux_psf for m in mess['measurements'] ] )
    rbs = np.array( [ m.score for m in mess['deepscores'] ] )
    assert np.all( np.isclose( mjds, expected_mjd[[3,5]], atol=0.1 ) )
    assert np.all( np.isclose( fluxen, expected_flux[[3,5]], rtol=1e-6 ) )
    assert np.all( np.isclose( rbs, expected_rb[[3,5]], atol=0.001 ) )

    # Combine date and r/b search
    mess = objobj.get_measurements_et_al( measprovid, deepprovid, mjd_min=60039, mjd_max=60041,
                                          min_deepscore=0.6 )
    mjds = np.array( [ m.mjd for m in mess['images'] ] )
    fluxen = np.array( [ m.flux_psf for m in mess['measurements'] ] )
    rbs = np.array( [ m.score for m in mess['deepscores'] ] )
    assert np.all( np.isclose( mjds, expected_mjd[[3]], atol=0.1 ) )
    assert np.all( np.isclose( fluxen, expected_flux[[3]], rtol=1e-6 ) )
    assert np.all( np.isclose( rbs, expected_rb[[3]], atol=0.001 ) )

    # TODO : test thresholds when those are implmeneted



def test_find_objects( sim_lightcurve_persistent_sources,
                       sim_lightcurve_complete_dses_module,
                       user ):
    # Start by just getting all of them.  (A bad idea in production,
    #  totally reasonable in this test.)
    allobjdata = Object.find_objects( provtag='sim_lightcurve' )
    provs = Provenance.get_for_tag( 'sim_lightcurve' )
    assert set( allobjdata.keys() ) == { 'params', 'objects' }

    info = allobjdata['objects']
    assert set( info.keys() ) == { 'object_id', 'name', 'ra', 'dec', 'gallat', 'n', 'minmag', 'maxsnr' }
    objs = { i: Object.get_by_id( i ) for i in info['object_id'] }
    assert all( objs[k].name == name for k, name in zip( info['object_id'], info['name'] ) )
    assert all( objs[k].ra == pytest.approx(ra, abs=1e-5) for k, ra in zip( info['object_id'], info['ra'] ) )
    assert all( objs[k].dec == pytest.approx(dec, abs=1e-5) for k, dec in zip( info['object_id'], info['dec'] ) )
    # assert all( objs[k].gallat == pytest.approx(g, abs=1e-5) for k, g in zip( info['object_id'], info['gallat'] ) )
    # This is broken right now; gallat is not getting saved to the database :(
    assert all( g is None for g in info['gallat'] )

    ltcvs = {}
    for objid in info['object_id']:
        ltcvs[objid] = Object.get_measurements_for_object( objid, provs['measuring'], provs['scoring'],
                                                           return_format='dictoflists' )
    assert all( len(ltcvs[i]['mjd']) == n for i, n in zip( info['object_id'], info['n'] ) )
    ltcvdfs  = { k: pandas.DataFrame(v) for k, v in ltcvs.items() }
    for v in ltcvdfs.values():
        v['snr'] = v['flux_psf'] / v['flux_psf_err']
    # To see contents: for k,v in ltcvdfs.items(): print(k); print( v[ ['mjd', 'snr', 'rb'] ] ); print("")
    #
    # Object breakdown:
    #   3 with 6 detections 60030 through 60055
    #   1 with 5 detections 60030 through 60045
    #   1 with 4 detections 60037, 60040, 60045, 60055
    #   1 with 2 detections 60040 and 60045
    #   11 with 1 detection : 60030, 60055, 60040, 60040, 60030, 60037, 60032, 60032, 60032, 60040, 60055
    #

    objdata = Object.find_objects( min_n=2, provtag='sim_lightcurve' )
    expected = set( i for i, n in zip( info['object_id'], info['n'] ) if n >= 2 )
    assert set( objdata['objects']['object_id'] ) == expected
    assert all( len(ltcvs[i]['mjd'] ) == n for i, n in zip( objdata['objects']['object_id'],
                                                    objdata['objects']['n'] ) )
    totngt2 = len( expected )
    tot = 0

    # Test ra/dec cuts
    ra = 123.45678
    dec = -3.14159

    objdata = Object.find_objects( min_n=2, provtag='sim_lightcurve', minra=ra, mindec=dec )
    expected = set( i for i, n in zip( info['object_id'], info['n'] )
                    if ( ( n >= 2 ) and ( objs[i].ra >= ra ) and ( objs[i].dec >= dec ) ) )
    assert set( objdata['objects']['object_id'] ) == expected
    assert all( len(ltcvs[i]['mjd'] ) == n for i, n in zip( objdata['objects']['object_id'],
                                                            objdata['objects']['n'] ) )
    tot += len( expected )

    objdata = Object.find_objects( min_n=2, provtag='sim_lightcurve', maxra=ra, maxdec=dec )
    expected = set( i for i, n in zip( info['object_id'], info['n'] )
                    if ( ( n >= 2 ) and ( objs[i].ra <= ra ) and ( objs[i].dec <= dec ) ) )
    assert set( objdata['objects']['object_id'] ) == expected
    assert all( len(ltcvs[i]['mjd'] ) == n for i, n in zip( objdata['objects']['object_id'],
                                                            objdata['objects']['n'] ) )
    tot += len( expected )

    objdata = Object.find_objects( min_n=2, provtag='sim_lightcurve', maxra=ra, mindec=dec )
    expected = set( i for i, n in zip( info['object_id'], info['n'] )
                    if ( ( n >= 2 ) and ( objs[i].ra <= ra ) and ( objs[i].dec >= dec ) ) )
    assert set( objdata['objects']['object_id'] ) == expected
    assert all( len(ltcvs[i]['mjd'] ) == n for i, n in zip( objdata['objects']['object_id'],
                                                            objdata['objects']['n'] ) )
    tot += len( expected )

    objdata = Object.find_objects( min_n=2, provtag='sim_lightcurve', minra=ra, maxdec=dec )
    expected = set( i for i, n in zip( info['object_id'], info['n'] )
                    if ( ( n >= 2 ) and ( objs[i].ra >= ra ) and ( objs[i].dec <= dec ) ) )
    assert set( objdata['objects']['object_id'] ) == expected
    assert all( len(ltcvs[i]['mjd'] ) == n for i, n in zip( objdata['objects']['object_id'],
                                                            objdata['objects']['n'] ) )
    tot += len( expected )
    assert tot == totngt2

    # As of the RNG on 2026-12-11, there was one object that matched here
    ra0 = 123.461672
    ra1 = 123.461673
    objdata = Object.find_objects( min_n=2, provtag='sim_lightcurve', minra=ra0, maxra=ra1 )
    expected = set( i for i, n in zip( info['object_id'], info['n'] )
                    if ( ( n >= 2 ) and ( objs[i].ra >= ra0 ) and ( objs[i].ra <= ra1 ) ) )
    assert len(expected) == 1
    assert set( objdata['objects']['object_id'] ) == expected
    assert all( len(ltcvs[i]['mjd'] ) == n for i, n in zip( objdata['objects']['object_id'],
                                                            objdata['objects']['n'] ) )

    # Test minsn
    objdata = Object.find_objects( min_n=2, minsn=10, provtag='sim_lightcurve' )
    expected = set( k for k, df in ltcvdfs.items() if ( (df.snr >= 10. ).sum() >= 2 ) )
    assert len(expected) < totngt2
    assert len(expected) == 4
    assert set( objdata['objects']['object_id'] ) == expected

    # Test minrb
    n = 2
    rbcut = 0.73
    sncut = 50.

    objdata = Object.find_objects( min_n=n, minrb=rbcut, provtag='sim_lightcurve' )
    expected = set( k for k, df in ltcvdfs.items() if ( ( df.rb >= rbcut ).sum() >= n ) )
    assert len(expected) == 3
    assert set( objdata['objects']['object_id'] ) == expected


    objdata = Object.find_objects( min_n=1, minrb=rbcut, provtag='sim_lightcurve' )
    expected = set( k for k, df in ltcvdfs.items() if ( ( df.rb >= rbcut ).sum() >= 1 ) )
    assert len(expected) == 6
    assert set( objdata['objects']['object_id'] ) == expected

    # Test minsn and minrb together
    objdata = Object.find_objects( min_n=n, minrb=rbcut, minsn=sncut, provtag='sim_lightcurve' )
    expected = set( k for k, df in ltcvdfs.items() if ( ( (df.rb >= rbcut) & (df.snr >= sncut) ).sum() >= n ) )
    assert len(expected) == 2
    assert set( objdata['objects']['object_id'] ) == expected

    objdata = Object.find_objects( min_n=1, minrb=rbcut, minsn=sncut, provtag='sim_lightcurve' )
    expected = set( k for k, df in ltcvdfs.items() if ( ( (df.rb >= rbcut) & (df.snr >= sncut) ).sum() >= 1 ) )
    assert len(expected) == 5
    assert set( objdata['objects']['object_id'] ) == expected

    # If we ask for at least 2 detections between 60025 and 60042, we should just get the first 5
    objdata = Object.find_objects( provtag='sim_lightcurve', include_mjd0=60025, include_mjd1=60042, include_min_n=2 )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( (df.mjd >= 60025) & (df.mjd <= 60042) ).sum() >= 2 )
    assert len(expected) == 5
    assert set( objdata['objects']['object_id'] ) == expected

    # If we want the sn to be at least 10, that will thow out one of the five
    objdata = Object.find_objects( provtag='sim_lightcurve', include_mjd0=60025, include_mjd1=60042,
                                   include_minsn=10., include_min_n=2 )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( (df.mjd >= 60025) & (df.mjd <= 60042) & (df.snr >= 10.) ).sum() >= 2 )
    assert len(expected) == 4
    assert set( objdata['objects']['object_id'] ) == expected

    # If we exclude anything with a detection with mjd > 60050 that leaves us with just one
    objdata = Object.find_objects( provtag='sim_lightcurve', include_mjd0=60025, include_mjd1=60042,
                                   include_min_n=2, exclude_mjd1=60050, exclude_max_n=0 )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( (df.mjd >= 60025) & (df.mjd <= 60042) ).sum() >= 2 )
                         and ( (df.mjd >= 60050).sum() < 1 ) ) )
    assert len(expected) == 1
    assert set( objdata['objects']['object_id'] ) == expected

    # Unless we only count excludes with snr>10; then we have 3 left
    objdata = Object.find_objects( provtag='sim_lightcurve', include_mjd0=60025, include_mjd1=60042,
                                   include_min_n=2, exclude_mjd1=60050, exclude_max_n=0, exclude_minsn=10. )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( (df.mjd >= 60025) & (df.mjd <= 60042) ).sum() >= 2 )
                         and ( ( (df.mjd >= 60050) & (df.snr >= 10.) ).sum() < 1 ) ) )
    assert len(expected) == 3
    assert set( objdata['objects']['object_id'] ) == expected

    # Just as a further test, bump the include top to 60047.  That will have the previous 3, but will
    #   also pull in the one with just two detections at 60040 and 60045.
    objdata = Object.find_objects( provtag='sim_lightcurve', include_mjd0=60025, include_mjd1=60047, include_min_n=2,
                                   exclude_mjd1=60050, exclude_max_n=0, exclude_minsn=10 )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( (df.mjd >= 60025) & (df.mjd <= 60047) ).sum() >= 2 )
                         and ( ( (df.mjd >= 60050) & (df.snr >= 10.) ).sum() < 1 ) ) )
    assert len(expected) == 4
    assert set( objdata['objects']['object_id'] ) == expected

    # Add a total min_n=3 to this, back down to 3 results
    objdata = Object.find_objects( provtag='sim_lightcurve', include_mjd0=60025, include_mjd1=60047, include_min_n=2,
                                   exclude_mjd1=60050, exclude_max_n=0, exclude_minsn=10, min_n=3 )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( (df.mjd >= 60025) & (df.mjd <= 60047) ).sum() >= 2 )
                         and ( ( (df.mjd >= 60050) & (df.snr >= 10.) ).sum() < 1 )
                         and ( len(df) >= 3 ) ) )
    assert len(expected) == 3
    assert set( objdata['objects']['object_id'] ) == expected

    # Test just excluding.  If we exclude everything with a detection > 60050, that throws out 6 of the 17
    objdata = Object.find_objects( provtag='sim_lightcurve', exclude_mjd1=60050, exclude_max_n=0 )
    expected = set( k for k, df in ltcvdfs.items() if ( (df.mjd > 60050).sum() <= 0 ) )
    assert len(expected) == 11
    assert set( objdata['objects']['object_id'] ) == expected

    # If we exclude everything with a detection before 60039, we're left with the 2-detection object
    #    and five of the single-detection objects
    objdata = Object.find_objects( provtag='sim_lightcurve', exclude_mjd0=60039, exclude_max_n=0 )
    expected = set( k for k, df in ltcvdfs.items() if ( (df.mjd < 60039).sum() <= 0 ) )
    assert len(expected) == 6
    assert set( objdata['objects']['object_id'] ) == expected

    # If we also make the exclude dependent on S/N > 20, it brings back one of the six-detection objects
    #   and four of the one-detection objects
    objdata = Object.find_objects( provtag='sim_lightcurve', exclude_mjd0=60039, exclude_max_n=0, exclude_minsn=20. )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( (df.mjd < 60039) & (df.snr>=20.) ).sum() <= 0 ) )
    assert len(expected) == 11
    assert set( objdata['objects']['object_id'] ) == expected

    # If we exclude anything with s/n>20. outside (60039, 60046), we
    # keep one of the 6-detection objects, the 4-deteciton object, the 2-detection object,
    # and 6 of the 1-detection object (2 of which have a detection that's too low sn).
    objdata = Object.find_objects( provtag='sim_lightcurve', exclude_mjd0=60039, exclude_mjd1=60046,
                                   exclude_max_n=0, exclude_minsn=20. )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( (df.mjd < 60039) | ( df.mjd > 60046 ) ) & (df.snr>=20.) ).sum() <= 0 ) )
    assert len(expected) == 9
    assert set( objdata['objects']['object_id'] ) == expected

    # If we add a minimum of two detections, that will keep just the 6-, 4-, and 2-detection objects
    objdata = Object.find_objects( provtag='sim_lightcurve', exclude_mjd0=60039, exclude_mjd1=60046,
                                   exclude_max_n=0, exclude_minsn=20., min_n=2 )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( ( (df.mjd < 60039) | (df.mjd > 60046) ) & (df.snr>=20.) ).sum() <= 0 )
                         and len(df) >= 2 ) )

    assert len(expected) == 3
    assert set( objdata['objects']['object_id'] ) == expected

    # If instead we throw out things with more than two s/n>20 detections outside [60039,60046],
    #   We throw out two of the 6-detection objects and the 5-detection object
    objdata = Object.find_objects( provtag='sim_lightcurve', exclude_mjd0=60039, exclude_mjd1=60046,
                                   exclude_max_n=2, exclude_minsn=20. )
    expected = set( k for k, df in ltcvdfs.items()
                    if ( ( ( (df.mjd < 60039) | ( df.mjd > 60046 ) ) & (df.snr>=20.) ).sum() <= 2 ) )
    assert len(expected) == 14
    assert set( objdata['objects']['object_id'] ) == expected

    # TODO : test include_minrb, exclude_minrb

    # TODO : expand fixture to have more than one filter so we can test min. distinct filters


def test_object_legacy_survey_match( test_config ):
    liuserver = test_config.value( 'measuring.liumatch_server' )
    objid = uuid.uuid4()
    try:
        obj = Object( _id=objid, ra=7.01241, dec=-42.96943, name='test_olsm_object',
                      is_test=True, is_bad=False )
        obj.calculate_coordinates()
        with SmartSession() as sess:
            # This is the RA and Dec of a known SN from DECAT-DDF, also used
            #   in several other tests
            sess.add( obj )
            sess.commit()

        def compare_matches( Alist, BList, no_match_radius=False ):
            assert len( Alist ) == len( BList )
            for a, b in zip( Alist, BList ):
                assert asUUID(a.object_id) == asUUID(b.object_id)
                assert no_match_radius or ( a.match_radius == b.match_radius )
                assert a.lsid == b.lsid
                assert a.ra == pytest.approx( b.ra, abs=0.1/3600. / np.cos( a.dec * np.pi / 180. ) )
                assert a.dec == pytest.approx( b.dec, abs=0.1/3600. )
                assert a.dist == pytest.approx( b.dist, abs=0.01 )
                assert a.xgboost == pytest.approx( b.xgboost, abs=0.001 )
                assert a.is_star == b.is_star

        # Try to find and commit new objects
        firstmatches = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=10, liuserver=liuserver )
        assert len(firstmatches) == 4
        assert all( asUUID(m.object_id) == asUUID(objid) for m in firstmatches )
        assert firstmatches[0].lsid == 10995226531340506
        assert firstmatches[0].dist == pytest.approx( 1.131, abs=0.01 )
        assert firstmatches[0].white_mag == pytest.approx( 19.93, abs=0.01 )
        assert not firstmatches[0].is_star
        assert firstmatches[0].xgboost < 0.002

        # Make sure they got committed
        with SmartSession() as sess:
            savedmatches = ( sess.query( ObjectLegacySurveyMatch )
                             .filter( ObjectLegacySurveyMatch.object_id==obj.id,
                                      ObjectLegacySurveyMatch.match_radius==int( 10. * 1000 ) )
                             .order_by( ObjectLegacySurveyMatch.dist )
                             .all() )
            compare_matches( firstmatches, savedmatches )

        # See if we get the same matches when we ask for matches
        # (Also, don't pass a liuserver, since the code that uses it shouldn't be run.)
        matches = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=10 )
        compare_matches( firstmatches, matches )

        # Ask for a different radius and make sure we get fewer matches
        matches_r5 = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=5, liuserver=liuserver )
        assert len(matches_r5) < len(matches)
        compare_matches( matches_r5, firstmatches[0:2], no_match_radius=True )

        # Twiddle one of the magnitudes and make sure we get yelled at if we try to verify_existing
        with PsycopgConnection() as con:
            cursor = con.cursor()
            cursor.execute( "UPDATE object_legacy_survey_match SET white_mag=19.90 "
                            "WHERE object_id=%(oid)s AND lsid=%(lsid)s",
                            { 'oid': objid, 'lsid': 10995226531340506 } )
            con.commit()
        with pytest.raises( RuntimeError, match=( "Catalog matches for ObjectLegacySurveyMatch don't match "
                                                  "what is already saved in the database!" ) ):
            _ = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=10, liuserver=liuserver,
                                                            verify_existing=True )

        # But if we turn off verify_existing, we should get the thing I just munged
        matches = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=10 )
        assert matches[0].object_id == firstmatches[0].object_id
        assert matches[0].lsid == firstmatches[0].lsid
        assert matches[0].match_radius == firstmatches[0].match_radius
        assert matches[0].white_mag != firstmatches[0].white_mag

        # Unmung, and add a new match to verify that it yells at us if the number doesn't match
        with PsycopgConnection() as con:
            cursor = con.cursor()
            cursor.execute( "UPDATE object_legacy_survey_match SET white_mag=19.93 "
                            "WHERE object_id=%(oid)s AND lsid=%(lsid)s",
                            { 'oid': objid, 'lsid': 10995226531340506 } )
            cursor.execute( "INSERT INTO object_legacy_survey_match(object_id,match_radius,lsid,ra,dec,dist,"
                            "                                       white_mag,xgboost, is_star) "
                            "VALUES(%(objid)s,10000,%(lsid)s,%(ra)s,%(dec)s,%(dist)s,%(mag)s,%(xgb)s,%(iss)s)",
                            { 'objid': objid,
                              'lsid': 666,
                              'ra': obj.ra,
                              'dec': obj.dec,
                              'dist': 0.,
                              'mag': 19.99,
                              'xgb': 1.0,
                              'iss': True } )
            con.commit()

        with pytest.raises( RuntimeError, match=( "Catalog matches for ObjectLegacySurveyMatch don't match "
                                                  "what is already saved in the database!" ) ):
            _ = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=10, liuserver=liuserver,
                                                            verify_existing=True )

        # Make sure we get what I patched in if we don't verify existing:
        matches = ObjectLegacySurveyMatch.get_object_matches( obj.id, radius=10 )
        assert len(matches) == 5
        assert matches[0].white_mag == pytest.approx( 19.99, abs=0.01 )
        assert matches[1].white_mag == pytest.approx( 19.93, abs=0.01 )

        # TODO : test that the "null" entry gets added when there are no matches

    finally:
        with PsycopgConnection() as con:
            cursor = con.cursor()
            cursor.execute( "DELETE FROM object_legacy_survey_match WHERE object_id=%(id)s", { 'id': objid } )
            cursor.execute( "DELETE FROM objects WHERE _id=%(id)s", { 'id': objid } )
            con.commit()


def test_object_gaia_match( test_config ):
    objid = uuid.uuid4()
    objid2 = uuid.uuid4()
    catex = None
    try:
        # Make an object on a gaia star where I know there are 3 other stars within 20",
        #  and an object where I know there is no gaia star within 20"
        obj = Object( _id=objid, ra=180.10710589163787, dec=-30.099665448859035, name='test_gaiamatch_object',
                      is_test=True, is_bad=False )
        obj.calculate_coordinates()
        obj2 = Object( _id=objid2, ra=180., dec=-30., name='test_gaiamatch_object_2', is_test=True, is_bad=False )
        with SmartSession() as sess:
            sess.add( obj )
            sess.add( obj2 )
            sess.commit()

        def compare_gaias( AList, BList, no_match_radius=False ):
            assert len(AList) == len(BList)
            for a, b in zip( AList, BList ):
                assert asUUID(a.object_id) == asUUID(b.object_id)
                assert no_match_radius or ( a.match_radius == b.match_radius )
                assert a.gaia_sourceid == b.gaia_sourceid
                assert a.gaia_starprob == pytest.approx( b.gaia_starprob, abs=0.001 )
                assert a.gaia_quasarprob == pytest.approx( b.gaia_quasarprob, abs=0.001 )
                assert a.gaia_galaxyprob == pytest.approx( b.gaia_galaxyprob, abs=0.001 )

        firstgaias = ObjectGaiaMatch.get_object_matches( obj.id, radius=20 )
        assert len(firstgaias) == 4
        assert all( [ g.dist <= 20. for g in firstgaias ] )

        # Make sure we get only the first 2 asking for a 15" radius
        gaias = ObjectGaiaMatch.get_object_matches( obj.id, radius=15 )
        compare_gaias( firstgaias[0:2], gaias, no_match_radius=True )

        # Get a catalog excerpt for later usage
        fakeimage = types.SimpleNamespace()
        fakeimage.ra = 180.25
        fakeimage.dec = -30.25
        fakeimage.ra_corner_00, fakeimage.ra_corner_01, fakeimage.minra = 180.0, 180.0, 180.0
        fakeimage.ra_corner_10, fakeimage.ra_corner_11, fakeimage.maxra = 180.5, 180.5, 180.5
        fakeimage.dec_corner_00, fakeimage.dec_corner_10, fakeimage.mindec = -30.5, -30.5, -30.5
        fakeimage.dec_corner_01, fakeimage.dec_corner_11, fakeimage.maxdec = -30., -30., -30.
        catex = fetch_gaia_dr3_excerpt( fakeimage, maxmags=None, magrange=None )

        # NEVER DO THIS IN REAL LIFE.  I'm editing the config to make
        #   the gaia server not-contactable, to make sure the next
        #   couple get_object_matches calls do not contact the gaia
        #   server.  You are not supposed to muck about with the config
        #   like this.
        orig_gaia_url = test_config.value( 'catalog_gaiadr3.server_url' )
        orig_static = test_config._static
        try:
            test_config._static = False
            test_config.set_value( 'catalog_gaiadr3.server_url', 'https://localhost:666' )

            # Make sure that if we ask for a set that's already there, we get it
            gaias = ObjectGaiaMatch.get_object_matches( obj.id, radius=20 )
            compare_gaias( firstgaias, gaias )

            #  Make sure that we can work with a pre-existing catalog excerpt.  Use a
            #    new radius so it won't just grab the pre-existing ones
            gaias = ObjectGaiaMatch.get_object_matches( obj.id, radius=18., gaiacat=catex )
            compare_gaias( firstgaias[0:3], gaias, no_match_radius=True )

        finally:
            test_config.set_value( 'catalog_gaiadr3.server_url', orig_gaia_url )
            test_config._static = orig_static

        # At this point there should be 9 entries in the object_gaia_match table for
        #   our object : 4 from radius 20, 2 from 15, and 3 from 18
        with PsycopgConnection() as con:
            cursor = con.cursor( row_factory=psycopg.rows.dict_row )
            cursor.execute( "SELECT * FROM object_gaia_match WHERE object_id=%(id)s", { 'id': objid } )
            rows = cursor.fetchall()
            assert len(rows) == 9
            assert len( [ r for r in rows if r['match_radius'] == 20000 ] ) == 4
            assert len( [ r for r in rows if r['match_radius'] == 18000 ] ) == 3
            assert len( [ r for r in rows if r['match_radius'] == 15000 ] ) == 2

        # Test that the "null" entry gets added when there are no matches, and that once
        #   it's there the external server isn't hit again

        gaias = ObjectGaiaMatch.get_object_matches( obj2.id, radius=5 )
        assert len(gaias) == 0
        with PsycopgConnection() as con:
            cursor = con.cursor( row_factory=psycopg.rows.dict_row )
            cursor.execute( "SELECT * FROM no_object_gaia_matches WHERE object_id=%(id)s", { 'id': objid2 } )
            rows = cursor.fetchall()
            assert len(rows) == 1
            assert rows[0]['match_radius'] == 5000

        orig_gaia_url = test_config.value( 'catalog_gaiadr3.server_url' )
        orig_static = test_config._static
        try:
            test_config._static = False
            test_config.set_value( 'catalog_gaiadr3.server_url', 'https://localhost:666' )
            gaias = ObjectGaiaMatch.get_object_matches( obj2.id, radius=5 )
            assert len(gaias) == 0
        finally:
            test_config.set_value( 'catalog_gaiadr3.server_url', orig_gaia_url )
            test_config._static = orig_static

        # MORE -- test failure modes, etc.

    finally:
        if catex is not None:
            catex.delete_from_disk_and_database()
        with PsycopgConnection() as con:
            cursor = con.cursor()
            cursor.execute( "DELETE FROM object_gaia_match WHERE object_id=%(id)s", { 'id': objid } )
            cursor.execute( "DELETE FROM no_object_gaia_matches WHERE object_id=%(id)s", { 'id': objid } )
            cursor.execute( "DELETE FROM objects WHERE _id=ANY(%(ids)s)", { 'ids': [ objid, objid2 ] } )
            con.commit()
