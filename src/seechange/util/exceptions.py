"""Standard exceptions for the pipeline."""

import io


class CatalogNotFoundError( RuntimeError ):
    """A CatalogExcerpt was not found."""

    def __init__( self, *args, **kwargs ):
        super().__init__( self, *args, **kwargs )


class SubprocessFailure( RuntimeError ):
    """A subprocess didn't return success."""

    def __init__( self, response, premessage=None, *args, **kwargs ):
        strio = io.StringIO()
        if premessage is not None:
            strio.write( f"{premessage}\n" )
        strio.write( f"Subprocess {response.args[0] if isinstance(response.args,list) else response.args} "
                     f"returned {response.returncode}\n" )
        strio.write( f"arguments: {response.args}\n" )
        strio.write( f"stdout:\n{response.stdout.decode('utf-8')}\n" )
        strio.write( f"stderr:\n{response.stderr.decode('utf-8')}\n" )
        self.message = strio.getvalue()
        super().__init__( self, self.message, *args, **kwargs )

    def __str__( self ):
        return self.message


class BadMatchException( RuntimeError ):
    """A process matching two catalogs/source lists found too few matches, or the residuals were too large."""

    def __init__( self, *args, **kwargs ):
        super().__init__( self, *args, **kwargs )


class DatabaseCorruptionError( RuntimeError ):
    def __init__( self, table, nrows=None, params=None, shouldnothappen=True ):
        if nrows is None:
            msg = f"Database corruption error in table {table}"
            if params is not None:
                msg += f"with {params}"
        else:
            msg = f"Database corrpution error: {table} has {nrows} rows"
            if params is not None:
                if isinstance( params, ( uuid.UUID, str ) ):
                    msg += f" with id {params}"
                else:
                    msg += f" for {params}"
            if shouldnothappen:
                msg += "; this should never happen."
        
        super().__init__( msg )
