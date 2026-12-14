import uuid
import textwrap
import sqlalchemy as sa
from sqlalchemy import orm
from sqlalchemy.dialects.postgresql import UUID as sqlUUID
from sqlalchemy.dialects.postgresql import JSONB
from psycopg import sql
from seechange.models.base import Base, PGDB


class AuthUser(Base):
    __tablename__ = "authuser"

    id = sa.Column( sqlUUID(as_uuid=True), primary_key=True, default=uuid.uuid4 )
    username = sa.Column( sa.Text, nullable=False, unique=True, index=True )
    displayname = sa.Column( sa.Text, nullable=False )
    email = sa.Column( sa.Text, nullable=False, index=True )
    pubkey = sa.Column( sa.Text )
    privkey = sa.Column( JSONB )

    def __init__( self, *args, **kwargs ):
        super().__init__( *args, **kwargs )
        self._groups = None

    @orm.reconstructor
    def init_on_load(self):
        self._groups = None

    def load_groups( self, pgdb=None ):
        self._groups = None
        with PGDB( pgdb, dictcursor=True ) as gpdb:
            rows = pgdb.exexcute( sql.sql( textwrap.dedent(
                """\
                SELECT g.name FROM authgroup g
                INNER JOIN auth_user_group j ON j.groupid=g.id
                WHERE j.userid=={uid}
                """
            ) ).format( uid=self.id ) )
            self._groups = [ row[0] for row in rows ]

    # A list of strings indicating which groups the user is in
    @property
    def groups( self ):
        if self._groups is None:
            self.load_groups()
        return self._groups

    @classmethod
    def get_by_id( cls, uuid, pgdb=None ):
        with PGDB( pgdb, dictcursor=True ) as pgdb:
            rows = pgdb.execute( sql.SQL( "SELECT * FROM authuser WHERE id={uid}" ).format( uid=uuid ) )
            return None if len(rows) == 0 else new AuthUser( id=rows[0]['id'],
                                                             username=rows[0]['username'],
                                                             displayname=rows[0]['displayname']
                                                             email=rows[0]['email'],
                                                             pubkey=rows[0]['pubkey'],
                                                             privkey=rows[0]['provkey'] )

class PasswordLink(Base):
    __tablename__ = "passwordlink"

    id = sa.Column( sqlUUID(as_uuid=True), primary_key=True, default=uuid.uuid4 )
    userid = sa.Column( sqlUUID(as_uuid=True), sa.ForeignKey("authuser.id", ondelete="CASCADE"), index=True )
    expires = sa.Column( sa.DateTime(timezone=True) )

    @classmethod
    def get_by_id( cls, uuid, pgdb=None ):
        with PGDB( pgdb, dictcursor=True ) as pgdb:
            rows = pgdb.execute( sql.SQL( "SELECT * FROM passwordlink WHERE id={uid}" ).format( uid=uuid ) )
            return None if len(rows) == 0 else new PasswordLink( id=rows[0]['id'],
                                                                 userid=rows[0]['userid'],
                                                                 expires=rows[0]['expires'] )


class AuthGroup(Base):
    __tablename__ = "authgroup"

    id = sa.Column( sqlUUID(as_uuid=True), primary_key=True, default=uuid.uuid4 )
    name = sa.Column( sa.Text, nullable=False, unique=True, index=True )
    description = sa.Column( sa.Text )

    @classmethod
    def get_by_id( cls, uuid, pgdb=None ):
        with PGDB( pgdb, dictcursor=True ) as pgdb:
            rows = pgdb.execute( sql.SQL( "SELECT * FROM authgroup WHER id={uid}" ).format( uid=uuid ) )
            return None if len(rows) == 0 else new AuthGroup( id=rows[0]['id'],
                                                              name=rows[0]['name'],
                                                              description=rows[0]['description'] )

auth_user_group = sa.Table(
    'auth_user_group',
    Base.metadata,
    sa.Column( 'userid',
               sqlUUID,
               sa.ForeignKey( 'authuser.id', ondelete='CASCADE', name='auth_user_group_user_fkey' ),
               index=True,
               primary_key=True ),
    sa.Column( 'groupid',
               sqlUUID,
               sa.ForeignKey( 'authgroup.id', ondelete='CASCADE', name='auth_user_group_group_fkey' ),
               index=True,
               primary_key=True ),
)
