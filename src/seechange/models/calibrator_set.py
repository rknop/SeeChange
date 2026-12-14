import uuid
import textwrap
import types

from psycopg import sql

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID as sqlUUID

from seechange.models.base import PGDB, Base, UUIDMixin, HasProvenance, SeeChangeBase
from seechange.models.provenance import Provenance
from seechange.models.instrument import Instrument
from seechange.models.image import Image
from seechange.models.datafile import DataFile
from seechange.util.util import asUUID, DatabaseCorruptionError


calibset_datafile_or_image_id = sa.Table(
    'calibset_datafile_or_image_id',
    Base.metadata,
    sa.Column( 'calibrator_set_id',
               sqlUUID,
               sa.ForeignKey( 'calibrator_sets._id', ondelete='CASCADE', name='cset_datafile_or_image_calibset_fkey' ),
               nullable=False,
               index=True ),
    sa.Column( 'field',
               sa.Text,
               nullable=False,
               index=False,
               doc="Name of the field (zero, dark, flat, etc.)" ),
    sa.Column( 'datafile_id',
               sqlUUID,
               sa.ForeignKey( 'data_files._id', ondelete='RESTRICT', name='cset_datafile_or_image_datafile_fkey' ),
               nullable=True,
               index=True ),
    sa.Column( 'image_id',
               sqlUUID,
               sa.ForeignKey( 'images._id', ondelete='RESTRICT', name='cset_datafile_or_image_image_fkey' ),
               nullable=True,
               index=True ),
    sa.UniqueConstraint( 'calibrator_set_id', 'datafile_id', 'image_id', name='cset_datafile_or_image_unique' ),
    sa.CheckConstraint( 'NOT ( datafile_id IS NULL AND image_id IS NULL )', name='cset_datafile_or_image_not_null' ),
    sa.CheckConstraint( 'datafile_id IS NULL OR image_id IS NULL', name='cset_datafile_or_image_null' )
)


# Issue #516
#
# I found a new reason to hate SQLAlchmey
#
# If I put "Base" in the list here first, the super().__init__() call
# below never calls the HasProvenance init.  Yes, SQLAlchemy was not
# satisfied with totally screwing up your ability to communicate with
# your SQL database, it ALSO HAD TO FREAKING SCREW UP PYTHON CLASS
# INHERITANCE.  Why does anybody ever use this?????
class CalibratorSet( UUIDMixin, HasProvenance, Base ):
    """Represents a collection of datafiles and/or images used in preprocessing.

    You can't set fields of this object after creation.  (I mean, you
    can, python will let you, but you will cause total chaos if you do.)

    Properties available include:
       id              [uuid]
       instrument      [str -- name of instrument]
       provenance_id   [str or None]
       section_id      [str or None]
       band            [str or None]
       validity_start  [mjd]
       validity_end    [mjd]
       image_ids       [dict of which: uuid]
       datafile_ids    [dict of which: uuid]
       provenacne      [Provenance]

    There are two methods, image(which) and datafile(which), which lazy
    load an Image or DataFile (respectively) when accessed (assuming
    which is a key of the appropriate *_ids dictionary).

    In the above, which is any of (zero, dark, flat, linearity, fringe,
    illumination)

    This is a weird object in that the provenance is determined by the
    object at creation, not by the process that makes it.

    THIS CLASS MAY NOT BE USED WITH SQLALCHEMY ORM STUFF, it doesn't
    have the right support built-in.  But you shouldn't be using any
    SQLAlchemy anywhere in new SeeChange code anyway, because we're
    trying to get rid of it.

    """

    __tablename__ = 'calibrator_sets'

    @property
    def id( self ):
        # Never auto-make ids for this class, to avoid database duplication.
        return self._id

    @id.setter
    def id( self, val ):
        raise RuntimeError( "You cannot set the id of a CalibratorSet" )

    provenance_id = sa.Column(
        sa.ForeignKey( 'provenances._id', ondelete="CASCADE", name='calibrator_set_provenance_id_fkey' ),
        nullable=False,
        index=True,
        doc="Provenance id for this object"
    )

    instrument=sa.Column(
        sa.Text,
        nullable=False,
        index=True,
        doc="Instrument this calibrator set is for"
    )

    section_id=sa.Column(
        sa.Text,
        nullable=True,
        index=True,
        doc="Section ID this calibrator set is for"
    )

    band=sa.Column(
        sa.Text,
        nullable=True,
        index=True,
        doc="Filter/band this calibrator set is for"
    )

    validity_start=sa.Column(
        sa.Float,
        nullable=True,
        index=True,
        doc="Earliest MJD of images for which this is a valid calibrator set.  NULL=to the beginning of time."
    )

    validity_end=sa.Column(
        sa.Float,
        nullable=True,
        index=True,
        doc="Latest MJD of images for which this is a valid calibrator set.  NULL=to the end of time."
    )


    @classmethod
    def generate_provenance( cls, instrument, process, upstreams, pgdb=None, do_not_insert=False ):
        seen = set()
        new_upstreams = []
        for upstream in upstreams:
            if isinstance( upstream, Provenance ):
                if upstream.id not in seen:
                    new_upstreams.append( upstream )
                    seen.add( upstream.id )
            else:
                if upstream not in seen:
                    new_upstreams.append( Provenance.get( upstream, must_exist=True, pgdb=pgdb ) )
                    seen.add( upstream )
            provenance = Provenance( process=process,
                                     parameters={ 'instrument': instrument },
                                     upstreams=new_upstreams,
                                     pgdb=pgdb )
        if not do_not_insert:
            provenance.insert_if_needed( pgdb=pgdb )

        return provenance


    def __init__( self, instrument, section_id=None, band=None, validity_start=None, validity_end=None,
                  upstreams=[], id=None, _id=None, created_at=None, modified=None, create_uudify=True,
                  process='secure_calibrators', provenance_id=None, pgdb=None, **kwargs ):
        """Make a CalibratorSet.

        Parameters
        ----------
          instrument: str
            Instrument this CalibratorSet is for.

          section_id: str, default None
            The sensor section this calibrator set is for.

          band: str, default None
            The band (filter) this calibrator set is for.

          validity_start: float, default None
            The earliest MJD of images for which this is a valid
            calibrator set.  None = no lower limit.

            When calibrator sets are searched, this number is
            used within ± 0.1.

          validity_end: float, default None
            The latest MJD of images for which this is a valid
            calibrator set.  None = no lower limit.

            when calibrator sets are searched, this number is
            used with ± 0.1.

          upstreams: list of Provenance or provenance id, default []
            IMPORTANT: you really want to include this, or everything
            will break, you'll probably nucleate a more stable vacuum
            and start a new big bang that will immediately wipe out the
            Earth, with a bubble of destruction expanding at the speed
            of light.  These are the provenances of all images and
            datafiles that *might* be included in this calibrator set.

            (Really: if you don't include this, then later you're going
            to run into trouble when you try to add a calibrator type
            for which you didn't have an upstream provenance.)

          id, _id: str, UUID; optional
            Set the id of the new CalibratorSet.  If both id and _id are
            given, id is ignored.  If you don't set this, one will be
            randomly assigned when necessary.

          *_image: Image, str, or UUID; optional
            * can be any of (zero, dark, flat, linearity, fringe,
            illumination).  Sets the Image for this calibitem to the
            passed image, or passed image id.

          *_datafile: Datafile, str, or UUID; optional
            * can be any of (zero, dark, flat, linearity, fringe,
            illumination).  Sets the DataFile for this calibitem to the
            passed datafile, or passed datafile id.  Can't give both
            *_image and *_datafile for the same calibitem.

          create_uudify : bool, default True
            ...here for compatibility with UUIDMixin.create, but not used.
            Always treated as True.

          created_at, modified: timezone-aware datetime.datetime or None
            Timestamps... don't set these, the database will.  I think.

          process: str, default 'secure_calibrators'
            The process to use in the generated provenance.  Ignored if
            you pass provenance_id, which you should never do (except in
            SeeChangeBase.create().)

          provenance_id : NEVER USE THIS
            It's used internally when CalibratorSet objects are created
            by loading from the database.  Instead, just make sure
            to pass the right upstreams.

        """
        super().__init__()
        # Call UUIDMixin.__init__ *again* (which seems scary, but, hey, it's just a function) to get _id set.
        # Have to do this because I don't trust the SQLAlchemy initializer not to do something funky, since
        #   _id is a column.
        # This will all be more elegant once Issue #516 is closed.
        UUIDMixin.__init__( self, _id=_id, id=id )

        self._images = {}
        self.image_ids = {}
        self._datafiles = {}
        self.datafile_ids = {}

        self.instrument = instrument
        self.section_id = None if section_id is None else str( section_id )
        self.band = None if band is None else str( band )
        self.validity_start = None if validity_start is None else float( validity_start )
        self.validity_end = None if validity_end is None else float( validity_end )
        self.created_at = created_at
        self.modified = modified
        self.provenance_id = provenance_id

        # Validate section_id
        if self.section_id is not None:
            instr = Instrument.get_instrument_instance( self.instrument )
            instr.check_section_id( self.section_id )

        # Generate provenance and stick it in the database
        with PGDB( pgdb ) as pgdb:
            if self.provenance_id is not None:
                self._provenance = Provenance.get( self.provenance_id, must_exist=True, pgdb=pgdb )
            else:
                self._provenance = self.generate_provenance( self.instrument, process, upstreams, pgdb=pgdb )
            self.provenance_id = self._provenance.id

        nukes = set()
        for key, value in kwargs.items():
            if key[-6:] == '_image':
                base = key[:-6]
                if isinstance( value, Image ):
                    self._images[base] = value
                    self.image_ids[base] = value.id
                else:
                    self.image_ids[base] = asUUID( value )
                nukes.add( key )
            elif key[-9:] == '_datafile':
                base = key[:-9]
                if base in self.image_ids.keys():
                    raise RuntimeError( f"Can't specify both {base}_image and {base}_datafile" )
                if isinstance( value, DataFile ):
                    self._datafiles[base] = value
                    self.datafile_ids[base] = value.id
                else:
                    self.datafile_ids[base] = asUUID( value )
                nukes.add( key )

        for key in nukes:
            del kwargs[ key ]
        if len(kwargs) > 0:
            raise ValueError( f"Unrecognized parameters passed to CalibratorSet: {list(kwargs.keys())}" )

        SeeChangeBase.__init__( self )

    @property
    def images( self ):
        return types.MappingProxyType( self._images )

    @property
    def datafiles( self ):
        return types.MappingProxyType( self._datafiles )

    def image( self, attr, pgdb=None ):
        if attr in self._images:
            return self._images[ attr ]

        elif attr in self.image_ids:
            self._images[ attr ] = Image.get_by_id( self.image_ids[attr], pgdb=pgdb )
            return self._images[ attr ]

        else:
            return None

    def datafile( self, attr, pgdb=None ):
        if attr in self._datafiles:
            return self._datafiles[ attr ]

        elif attr in self.datafile_ids:
            self._datafiles[ attr ] = DataFile.get_by_id( self.datafile_ids[attr], pgdb=pgdb )
            return self._datafiles[ attr ]

        else:
            return None

    def validate_consistency( self, pgdb=None ):
        # If pgdb is None, this doesn't really fully validate consistency

        boths = set()
        not_image = set()
        mismatch_image = set()
        missing_imid = set()
        not_datafile = set()
        mismatch_datafile = set()
        missing_dfid = set()
        missing_upstream = set()

        for attr, image in self._images.items():
            if not isinstance( image, Image ):
                not_image.add( attr )
            elif attr not in self.image_ids:
                missing_imid.add( attr )
            elif image.id != self.image_ids[ attr ]:
                mismatch_image.add( attr )

        for attr, datafile in self._datafiles.items():
            if not isinstance( datafile, DataFile ):
                not_datafile.add( attr )
            elif attr not in self.datafile_ids:
                missing_dfid.add( attr )
            elif datafile.id != self.datafile_ids[ attr ]:
                mismatch_datafile.add( attr )

        for attr in self.image_ids.keys():
            if attr in self.datafile_ids.keys():
                boths.add( attr )

        if pgdb is not None:
            for attr, imageid in self.image_ids.items():
                if attr in self.datafile_ids.keys():
                    boths.add( attr )

                im = self.image( attr, pgdb=pgdb )
                if im is not None:
                    if not isinstance( im, Image ):
                        not_image.add( attr )
                    elif im.id != imageid:
                        mismatch_image.add( attr )
                    elif im.provenance_id not in [ p.id for p in self.provenance.upstreams ]:
                        missing_upstream.add( attr )

            for attr, datafileid in self.datafile_ids.items():
                df = self.datafile( attr, pgdb=pgdb )
                if df is not None:
                    if not isinstance( df, DataFile ):
                        not_datafile.add( attr )
                    elif df.id != datafileid:
                        mismatch_datafile.add( attr )
                    elif df.provenance_id not in [ p.id for p in self.provenance.upstreams ]:
                        missing_upstream.add( attr )


        if any( len(x) > 0 for x in [ boths, not_image, mismatch_image, missing_imid, not_datafile,
                                      mismatch_datafile, missing_dfid, missing_upstream ] ):
            # TODO: descriptive error message
            raise RuntimeError( "CalibratorSet not self-consistent." )


    def existing_id( self, pgdb=None ):
        self.validate_consistency()

        q = sql.SQL( textwrap.dedent(
            """\
            SELECT c._id FROM calibrator_sets c
            WHERE provenance_id={provid}
              AND instrument={instrument}
              AND {filterclause}
              AND {sectionclause}
            """ ) ).format( provid=self.provenance_id, instrument=self.instrument,
                            filterclause=( sql.SQL( "band IS NULL" ) if self.band is None
                                           else sql.SQL( "band={band}" ).format(band=self.band) ),
                            sectionclause=( sql.SQL( "section_id IS NULL" ) if self.section_id is None
                                            else sql.SQL( "section_id={sec}" ).format(sec=self.section_id) ) )

        if self.validity_start is None:
            q += sql.SQL( "  AND validity_start IS NULL\n" )
        else:
            q += sql.SQL( "  AND validity_start >= {t0} AND validity_start <= {t1}\n"
                         ).format( t0=self.validity_start-0.1, t1=self.validity_start+0.1 )

        if self.validity_end is None:
            q += sql.SQL( "  AND validity_end IS NULL\n" )
        else:
            q += sql.SQL( "  AND validity_end >= {t0} AND validity_end <= {t1}\n"
                         ).format( t0=self.validity_end-0.1, t1=self.validity_end+0.1 )

        with PGDB( pgdb ) as pgdb:
            rows, _cols = pgdb.execute( q )
            if len( rows ) == 0:
                return None
            elif len( rows ) > 1:
                raise RuntimeError( f"Multiple redundant calibrator_sets in database: "
                                    f"{[row[0] for row in rows]}" )
            else:
                return rows[0][0]


    def insert( self, pgdb=None ):
        """Insert the CalibratorSet into the database.

        If it already exists, will validate that any known
        images/datafiles match what we have, and will insert records for
        any images/datafiles that aren't yet in the database.

        Will also fill in the image_ids and datafile_ids in this object
        from the database, if necessary.

        Parameters
        ----------
          pgdb: PGDB or None
            Database connection.  If not given, a new one will be opened
            and closed.

        """

        def collect_and_check( pgdb ):
            # This will also validate consistency
            existing_id = self.existing_id( pgdb=pgdb )
            if existing_id is None:
                return None, None, None
            else:
                known_images = set()
                known_datafiles = set()
                image_mismatches = set()
                datafile_mismatches = set()
                type_mismatches = set()
                # Pull down known image and datafile ids
                rows = pgdb.execute( sql.SQL( "SELECT field, datafile_id, image_id "
                                              "FROM calibset_datafile_or_image_id "
                                              "WHERE calibrator_set_id={me}" )
                                     .format( me=existing_id ) )
                for row in rows:
                    if row['image_id'] is not None:
                        if row['datafile_id'] is not None:
                            raise RuntimeError( "This should never happen." )

                        known_images.add( row['field'] )

                        if row['field'] in self.datafile_ids.keys():
                            type_mismatches.add( row['field'] )

                        if row['field'] in self.image_ids.keys():
                            if row['image_id'] != self.image_ids[ row['field'] ]:
                                image_mismatches.add( row['field'] )
                        else:
                            self.image_ids[ row['field'] ] = row['image_id']

                    elif row['datafile_id'] is not None:
                        known_datafiles.add( row['field'] )

                        if row['field'] in self.image_ids.keys():
                            type_mismatches.add( row['field'] )

                        if row['field'] in self.datafile_ids.keys():
                            if row['datafile_id'] != self.datafile_ids[ row['field'] ]:
                                datafile_mismatches.add( row['field'] )
                        else:
                            self.datafile_ids[ row['field'] ] = row['datafile_id']

                if any( len(x) > 0 for x in ( image_mismatches, datafile_mismatches, type_mismatches ) ):
                    # TODO : more verbose error message
                    raise ValueError( "CalibratorSet datafiles/images don't match what's in the database." )

                return existing_id, known_images, known_datafiles

        with PGDB( pgdb, dictcursor=True ) as pgdb:
            existing_id, known_images, known_datafiles = collect_and_check( pgdb )
            # Make sure to release any shared locks before we (maybe) try to grab a race condition lock later
            pgdb.rollback()

            locked = False
            try:
                if existing_id is None:
                    # To avoid race conditions, we have to lock the database and search again
                    # before inserting
                    pgdb.execute( "LOCK TABLE calibset_datafile_or_image_id" )
                    pgdb.execute( "LOCK TABLE calibrator_sets" )
                    locked = True
                    existing_id, known_images, known_datafiles = collect_and_check( pgdb )
                    if existing_id is None:
                        self._id = asUUID(self._id) if self._id is not None else uuid.uuid4()
                        pgdb.execute( sql.SQL( textwrap.dedent(
                            """\
                            INSERT INTO calibrator_sets(_id, provenance_id, instrument, section_id, band,
                                                        validity_start, validity_end)
                            VALUES ({me}, {provid}, {instr}, {sec}, {band}, {t0}, {t1})
                            """
                        ) ).format( me=self.id, provid=self.provenance_id, instr=self.instrument,
                                    sec=self.section_id, band=self.band,
                                    t0=self.validity_start, t1=self.validity_end ) )
                        missing_images = set( self.image_ids.keys() )
                        missing_datafiles = set( self.datafile_ids.keys() )
                    else:
                        self._id = existing_id
                        missing_images = set( self.image_ids.keys() ) - known_images
                        missing_datafiles = set( self.datafile_ids.keys() ) - known_datafiles

                else:
                    self._id = existing_id
                    # We existed, but now to avoid race conditions we have to lock
                    #   the linkage table and search again
                    if not locked:
                        pgdb.execute( "LOCK TABLE calibset_datafile_or_image_id" )
                    existing_id, known_images, known_datafiles = collect_and_check( pgdb )
                    if existing_id != self.id:
                        raise RuntimeError( "WTF???" )
                    missing_images = set( self.image_ids.keys() ) - known_images
                    missing_datafiles = set( self.datafile_ids.keys() ) - known_datafiles

                for imfield in missing_images:
                    pgdb.execute( sql.SQL( textwrap.dedent(
                        """\
                        INSERT INTO calibset_datafile_or_image_id(calibrator_set_id,field,datafile_id,image_id)
                        VALUES ({me},{field},NULL,{imid})
                        """
                    ) ).format( me=self.id, field=imfield, imid=self.image_ids[imfield] ) )

                for dffield in missing_datafiles:
                    pgdb.execute( sql.SQL( textwrap.dedent(
                        """\
                        INSERT INTO calibset_datafile_or_image_id(calibrator_set_id,field,datafile_id,image_id)
                        VALUES ({me},{field},{dfid},NULL)
                        """
                    ) ).format( me=self.id, field=dffield, dfid=self.datafile_ids[dffield] ) )

                pgdb.commit()

            finally:
                # Make sure we always release the lock
                pgdb.rollback()


    @classmethod
    def find_calibset( cls, instrument, mjd, band=None, section_id=None,
                       provenance_id=None, provtag=None, process='secure_calibrators',
                       with_images=[], with_datafiles=[], latest_validity_start=True,
                       return_all=False, pgdb=None ):
        """Find a CalibratorSet

        Parmaters
        ---------
          instrument: str, required
            Name of the instrument.

          mjd: float, required
            mjd of the imager for which we want calibrators.

          band: str, default None
            The filter of the calibrator set.  (None doesn't mean "any
            filter", it means that the band field of calibrator_sets is
            NULL).

          section_id: str, default None
            The section_id of the calibrator set.

          provenance_id: str or Provenance default None
            The provenance (or provenance id) of the calibrator set.
            Either this or provtag must be given.

          provtag: str, default None
            The provenance tag of the calibrator set.  Ignored if
            provenance_id is not None.

          process: str, default 'secure_calibrators'
            The process to use with provtag.

          latest_validity_start: bool, default True
             If True, returns the matching CalibratorSet (if any) with
             the highest validity_start.  If False, returns the matching
             CalibratorSet (if any) with the lowest validity_end.

             If return_all is true, affects the sorting (so that the one
             you want most should be earlier in the returned list).

          return_all: bool, default False
             If False, return either a CalibratorSet, or None (if one
             isn't found).  If True, return a list of CalibratorSet.

        Returns
        -------
          None or CalibratorSet or list
             See return_all above

        """
        _pgdb = pgdb

        with PGDB( _pgdb, dictcursor=True ) as pgdb:
            if provenance_id is None:
                if provtag is None:
                    raise ValueError( "Must give either provenance_id or provtag" )
                prov = Provenance.get_for_tag( provtag, process=process )
                if prov is None:
                    raise RuntimeError( f"Failed to find provenance for tag {provtag} process {process}" )
                provenance_id = prov.id
            elif isinstance( provenance_id, Provenance ):
                provenance_id = provenance_id.id

            where = sql.SQL( textwrap.dedent(
                """\
                WHERE c.instrument={instrument}
                  AND c.provenance_id={provid}
                  AND ( ( c.validity_start IS NULL ) OR ( c.validity_start-0.1 <= {mjd} ) )
                  AND ( ( c.validity_end IS NULL ) OR ( c.validity_end+0.1 >= {mjd} ) )
                  AND {bandclause}
                  AND {secclause}
                """
            ) ).format( instrument=instrument, provid=provenance_id, mjd=mjd,
                        bandclause=( sql.SQL( "c.band IS NULL" ) if band is None
                                     else sql.SQL( "c.band={band}" ).format( band=band ) ),
                        secclause=( sql.SQL( "c.section_id IS NULL" ) if section_id is None
                                    else sql.SQL( "c.section_id={sec}" ).format( sec=section_id ) ) )
            joins = sql.SQL("")
            n = 0
            for imfield in with_images:
                joins += sql.SQL( textwrap.dedent(
                    """\
                    INNER JOIN calibset_datafile_or_image_id {j}
                      ON c._id={j}.calibrator_set_id
                      AND {j}.field={field}
                      AND {j}.image_id IS NOT NULL
                    """
                ) ).format( j=sql.SQL( f'j{n}' ), field=imfield )
                n += 1
            for datafield in with_datafiles:
                joins += sql.SQL( textwrap.dedent(
                    """\
                    INNER JOIN calibset_datafile_or_image_id {j}
                      ON c._id={j}.calibrator_set_id
                      AND {j}.field={field}
                      AND {j}.datafile_id IS NOT NULL
                    """
                ) ).format( j=sql.SQL( f'j{n}' ), field=datafield )
                n += 1

            startorder = sql.SQL( "CASE WHEN c.validity_start IS NULL THEN '-infinity' ELSE c.validity_start END" )
            endorder = sql.SQL( "CASE WHEN c.validity_end IS NULL THEN 'infinity' ELSE c.validity_end END" )
            if latest_validity_start:
                orderby = sql.SQL( "ORDER BY\n  {start} DESC,\n  {end}" ).format( start=startorder, end=endorder )
            else:
                orderby = sql.SQL( "ORDER BY\n  {end},\n  {start} DESC" ).format( start=startorder, end=endorder )

            rows = pgdb.execute( sql.SQL( "SELECT c._id, c.validity_start, c.validity_end\n"
                                          "FROM calibrator_sets c\n{joins}\n{where}\n{orderby}" )
                                 .format( joins=joins, where=where, orderby=orderby ) )
            if len(rows) == 0:
                return [] if return_all else None

            elif return_all:
                return [ cls.get_by_id( row['_id'], pgdb=pgdb ) for row in rows ]

            else:
                return cls.get_by_id( rows[0]['_id'] )


    @classmethod
    def get_by_id( cls, uuid, pgdb=None ):
        with PGDB( pgdb, dictcursor=True ) as pgdb:
            q = sql.SQL( textwrap.dedent(
                """\
                SELECT c._id, c.provenance_id, c.instrument, c.section_id, c.band,
                       c.validity_start, c.validity_end,  c.created_at, c.modified,
                       j.field, j.image_id, j.datafile_id
                FROM calibrator_sets c
                LEFT JOIN calibset_datafile_or_image_id j ON j.calibrator_set_id=c._id
                WHERE c._id={uuid}
                """
            ) ).format( uuid=uuid )
            rows = pgdb.execute( q )

        instrument = rows[0]['instrument']
        kwargs = { k: rows[0][k] for k in ( '_id', 'provenance_id', 'section_id', 'band',
                                            'validity_start', 'validity_end', 'created_at', 'modified' ) }
        for row in rows:
            if row['image_id'] is not None:
                kwargs[f'{row["field"]}_image'] = row['image_id']
                if row['datafile_id'] is not None:
                    raise RuntimeError( f"Database corruption: both image_id and datafile_id are non-NULL "
                                        f"for {row['field']}, calibrator_sets {row['_id']}" )
            elif row['datafile_id'] is not None:
                kwargs[f'{row["field"]}_datafile'] = row['datafile_id']
            else:
                raise RuntimeError( f"Database corruption: both image_id and datafile_id are NULL "
                                    f"for {row['field']}, calibrator_sets {row['_id']}" )

        return CalibratorSet( instrument, **kwargs )


    def delete_from_disk_and_database( self, remove_folder=False, remove_downstreams=False, archive=False, pgdb=None ):
        if remove_downstreams:
            raise NotImplementedError( "Removing downstreams of a CalibratorSet not implemented." )

        with PGDB( pgdb ) as pgdb:
            pgdb.execute( sql.SQL( "DELETE FROM calibrator_sets WHERE _id={uuid}" ).format( uuid=self.id ) )
            pgdb.execute( sql.SQL( "DELETE FROM calibset_datafile_or_image_id WHERE calibrator_set_id={uuid}"
                                  ).format( uuid=self.id ) )
            pgdb.commit()
