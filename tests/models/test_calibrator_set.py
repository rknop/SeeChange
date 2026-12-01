import pytest
import uuid
import random

from models.base import PGDB
from models.image import Image
from models.datafile import DataFile
from models.calibrator_set import CalibratorSet
from models.provenance import ProvenanceTag


@pytest.fixture( scope='session' )
def loaded_calibrator_sets( bogus_image_factory, bogus_datafile_factory ):
    nukes = []
    barf = ''.join( random.choices( 'abcdefghijklmnopqrstuvwxyz', k=10 ) )
    csets = {}
    try:
        flat = bogus_image_factory( uuid.uuid4(), f'{barf}_flat' )
        nukes.append( flat )
        zero = bogus_image_factory( uuid.uuid4(), f'{barf}_zero' )
        nukes.append( zero )
        linearity = bogus_datafile_factory( uuid.uuid4(), f'{barf}_linearity.dat' )
        nukes.append( linearity )

        upstreams = [ flat.provenance_id, zero.provenance_id, linearity.provenance_id ]

        # ...going to do a test here in the fixture because we need to know that
        #   only the zero is loaded for the first test.

        zerocset = CalibratorSet( 'DemoInstrument', section_id='0', band='g',
                                  validity_start=60000., validity_end=60010., upstreams=upstreams,
                                  zero_image=zero )
        zerocset.insert()
        nukes.append( zerocset )
        assert set( zerocset.image_ids.keys() ) == { 'zero' }
        assert set( zerocset.datafile_ids.keys() ) == set()
        assert zerocset.image( 'zero' ).id == zero.id
        assert zerocset.image( 'flat' ) is None
        assert zerocset.datafile( 'linearity' ) is None
        assert 'flat' not in zerocset.image_ids
        assert 'linearity' not in zerocset.datafile_ids

        ProvenanceTag.addtag( 'test_calibrator_set', [ zerocset.provenance ] )

        # OK, if we make and insert a new CalibratorSet that is consistent, then
        #   it shouldn't actually create a new calibrator_sets row, but it should
        #   add the image rows to the database.
        cset = CalibratorSet( 'DemoInstrument', section_id='0', band='g',
                              validity_start=60000., validity_end=60010., upstreams=upstreams,
                              flat_image=flat, zero_image=zero, linearity_datafile=linearity )
        assert cset.provenance_id == zerocset.provenance_id
        cset.insert()
        csets['base'] = cset
        if cset.id != zerocset.id:
            nukes.append( cset )
            assert False
        assert cset.image( 'zero' ).id == zero.id
        assert cset.image( 'flat' ).id == flat.id
        assert cset.datafile( 'linearity' ).id == linearity.id

        cset = CalibratorSet( 'DemoInstrument', section_id='0', band='g',
                              validity_start=59999., validity_end=60010., upstreams=upstreams,
                              flat_image=flat, zero_image=zero, linearity_datafile=linearity )
        assert cset.provenance_id == zerocset.provenance_id
        cset.insert()
        nukes.append( cset )
        csets['earlierstart'] = cset

        cset = CalibratorSet( 'DemoInstrument', section_id='0', band='g',
                              validity_start=60000., validity_end=60011., upstreams=upstreams,
                              flat_image=flat, zero_image=zero, linearity_datafile=linearity )
        cset.insert()
        nukes.append( cset )
        csets['laterend'] = cset

        cset = CalibratorSet( 'DemoInstrument', section_id='0', band='r',
                              validity_start=60000., validity_end=60010., upstreams=upstreams,
                              flat_image=flat, zero_image=zero, linearity_datafile=linearity )
        assert cset.provenance_id == zerocset.provenance_id
        cset.insert()
        nukes.append( cset )
        csets['rband'] = cset

        cset = CalibratorSet( 'DemoInstrument', section_id='0', band='g',
                              validity_start=None, validity_end=60010., upstreams=upstreams,
                              flat_image=flat, zero_image=zero, linearity_datafile=linearity )
        assert cset.provenance_id == zerocset.provenance_id
        cset.insert()
        nukes.append( cset )
        csets['nostart'] = cset

        cset = CalibratorSet( 'DemoInstrument', section_id='0', band='g',
                              validity_start=60000., validity_end=None, upstreams=upstreams,
                              flat_image=flat, zero_image=zero, linearity_datafile=linearity )
        assert cset.provenance_id == zerocset.provenance_id
        cset.insert()
        nukes.append( cset )
        csets['noend'] = cset

        yield csets

    finally:
        with PGDB() as pgdb:
            pgdb.execute( "DELETE FROM provenance_tags WHERE tag='test_calibrator_set'" )
            nukes.reverse()
            for nuke in nukes:
                nuke.delete_from_disk_and_database( pgdb=pgdb )


def test_calibrator_set_create( loaded_calibrator_sets ):
    cset = loaded_calibrator_sets[ 'base' ]
    assert cset.instrument == 'DemoInstrument'
    assert cset.band == 'g'
    assert cset.section_id == '0'
    assert cset.validity_start == pytest.approx( 60000., abs=0.01 )
    assert cset.validity_end == pytest.approx( 60010., abs=0.01 )
    assert set( cset.images.keys() ) == { 'flat', 'zero' }
    assert set( cset.datafiles.keys() ) == { 'linearity' }
    assert isinstance( cset.image( 'flat' ), Image )
    assert isinstance( cset.image( 'zero' ), Image )
    assert isinstance( cset.datafile( 'linearity' ), DataFile )
    assert cset.image( 'linearity' ) is None
    assert cset.image( 'foo' ) is None
    assert cset.datafile( 'flat' ) is None
    assert cset.datafile( 'zero' ) is None
    assert cset.datafile( 'foo' ) is None

    assert set( cset.image_ids.keys() ) == { 'flat', 'zero' }
    assert set( cset.datafile_ids.keys() ) == { 'linearity' }


def test_calibrator_set_lazy_load( loaded_calibrator_sets ):
    cset = loaded_calibrator_sets[ 'base' ]
    cset._images = {}
    cset._datafiles = {}
    assert cset.image( 'flat' ).id == cset.image_ids[ 'flat' ]
    assert cset.image( 'zero' ).id == cset.image_ids[ 'zero' ]
    assert cset.image( 'linearity' ) is None
    assert cset.image( 'foo' ) is None
    assert cset.datafile( 'linearity' ).id == cset.datafile_ids[ 'linearity' ]
    assert cset.datafile( 'flat' ) is None
    assert cset.datafile( 'zero' ) is None
    assert cset.datafile( 'foo' ) is None


def test_calibrator_set_get_by_id( loaded_calibrator_sets ):
    cset = loaded_calibrator_sets[ 'base' ]
    newcset = CalibratorSet.get_by_id( cset.id )
    assert newcset.id == cset.id
    assert newcset.provenance_id == cset.provenance_id
    assert newcset._images == {}
    assert newcset._datafiles == {}
    assert set( newcset.image_ids.keys() ) == { 'flat', 'zero' }
    assert set( newcset.datafile_ids.keys() ) == { 'linearity' }
    assert newcset.image_ids[ 'flat' ] == cset.image_ids[ 'flat']
    assert newcset.image_ids[ 'zero' ] == cset.image_ids[ 'zero']
    assert newcset.datafile_ids[ 'linearity' ] == cset.datafile_ids[ 'linearity']

    assert newcset.image( 'flat' ).id == cset.image( 'flat' ).id
    assert newcset.image( 'zero' ).id == cset.image( 'zero' ).id
    assert newcset.datafile( 'linearity' ).id == cset.datafile( 'linearity' ).id
    assert newcset.image( 'linearity' ) is None
    assert newcset.image( 'foo' ) is None
    assert newcset.datafile( 'flat' ) is None
    assert newcset.datafile( 'zero' ) is None
    assert newcset.datafile( 'foo' ) is None


def test_calibrator_set_find_calibset( loaded_calibrator_sets ):
    csets = loaded_calibrator_sets
    provid = csets['base'].provenance_id

    res = CalibratorSet.find_calibset( 'Foo', 60005., band='g', section_id='0', provenance_id=provid )
    assert res is None

    res = CalibratorSet.find_calibset( 'Foo', 60005., band='g', section_id='0', provenance_id=provid,
                                       return_all=True )
    assert res == []

    res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0', provenance_id=provid )
    assert isinstance( res, CalibratorSet )
    assert res.id == csets['base'].id
    assert res.instrument == csets['base'].instrument
    assert res.provenance_id == provid
    assert res.band == csets['base'].band
    assert res.section_id == csets['base'].section_id
    assert res.validity_start == pytest.approx( csets['base'].validity_start, abs=0.01 )
    assert res.validity_end == pytest.approx( csets['base'].validity_end, abs=0.01 )
    assert res.image( 'flat' ).id == csets['base'].image( 'flat' ).id
    assert res.image( 'zero' ).id == csets['base'].image( 'zero' ).id
    assert res.datafile( 'linearity' ).id == csets['base'].datafile( 'linearity' ).id
    assert res.image_ids == csets['base'].image_ids
    assert res.datafile_ids == csets['base'].datafile_ids

    res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0',
                                       provtag='test_calibrator_set', with_images=['zero', 'flat'],
                                       with_datafiles=['linearity'] )
    assert isinstance( res, CalibratorSet )
    assert res.id == csets['base'].id

    with pytest.raises( RuntimeError, match='Failed to find provenance for tag foo process secure_calibrators' ):
        CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0',
                                     provtag='foo', with_images=['zero', 'flat'],
                                     with_datafiles=['linearity'] )

    for with_images in ( [], [ 'zero' ], [ 'flat' ] , [ 'zero', 'flat' ] ):
        for with_datafiles in ( [], [ 'linearity' ] ):
            res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0', provenance_id=provid,
                                               with_images=with_images, with_datafiles=with_datafiles )
            assert isinstance( res, CalibratorSet )
            assert res.id == csets['base'].id

            res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0', provenance_id=provid,
                                               with_images=with_images, with_datafiles=with_datafiles,
                                               return_all=True )
            assert isinstance( res, list )
            assert len(res) == 5
            # Default is latest_validity_start=True
            assert res[0].id == csets['base'].id
            assert res[1].id == csets['laterend'].id
            assert res[2].id == csets['noend'].id
            assert res[3].id == csets['earlierstart'].id
            assert res[4].id == csets['nostart'].id

            res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0', provenance_id=provid,
                                               with_images=with_images, with_datafiles=with_datafiles,
                                               return_all=True, latest_validity_start=False )
            assert isinstance( res, list )
            assert len(res) == 5
            assert res[0].id == csets['base'].id
            assert res[1].id == csets['earlierstart'].id
            assert res[2].id == csets['nostart'].id
            assert res[3].id == csets['laterend'].id
            assert res[4].id == csets['noend'].id

    res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0', provenance_id=provid,
                                       with_images=['fringe'] )
    assert res is None

    res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='g', section_id='0', provenance_id=provid,
                                       with_images=['fringe'], return_all=True )
    assert res == []

    for with_images in ( [], [ 'zero' ], [ 'flat' ] , [ 'zero', 'flat' ] ):
        for with_datafiles in ( [], [ 'linearity' ] ):
            res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='r', section_id='0', provenance_id=provid,
                                               with_images=with_images, with_datafiles=with_datafiles )
            assert isinstance( res, CalibratorSet )
            assert res.id == csets['rband'].id

            res = CalibratorSet.find_calibset( 'DemoInstrument', 60005., band='r', section_id='0', provenance_id=provid,
                                               with_images=with_images, with_datafiles=with_datafiles,
                                               return_all=True )
            assert isinstance( res, list )
            assert len( res ) == 1
            assert res[0].id == csets['rband'].id

    res = CalibratorSet.find_calibset( 'DemoInstrument', 59999.5, band='g', section_id='0', provenance_id=provid,
                                       with_images=['zero', 'flat'], with_datafiles=['linearity'] )
    assert isinstance( res, CalibratorSet )
    assert res.id == csets['earlierstart'].id

    res = CalibratorSet.find_calibset( 'DemoInstrument', 60010.5, band='g', section_id='0', provenance_id=provid,
                                       with_images=['zero', 'flat'], with_datafiles=['linearity'] )
    assert isinstance( res, CalibratorSet )
    assert res.id == csets['laterend'].id

    res = CalibratorSet.find_calibset( 'DemoInstrument', 59990., band='g', section_id='0', provenance_id=provid,
                                       with_images=['zero', 'flat'], with_datafiles=['linearity'] )
    assert isinstance( res, CalibratorSet )
    assert res.id == csets['nostart'].id

    res = CalibratorSet.find_calibset( 'DemoInstrument', 60020., band='g', section_id='0', provenance_id=provid,
                                       with_images=['zero', 'flat'], with_datafiles=['linearity'] )
    assert isinstance( res, CalibratorSet )
    assert res.id == csets['noend'].id
