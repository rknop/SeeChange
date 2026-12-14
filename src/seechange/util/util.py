import collections.abc
import numbers
import os
import io
import re
import pathlib
import time
import datetime
import dateutil.parser
import uuid
import json

import numpy as np

from astropy.time import Time

from util.logger import SCLogger


# **********************************************************************
# Use NotDefined (or an instance of NoValue) to flag that an option or
#   property isn't set, in case None isn't adequate.  (E.g. if setting
#   it to None is a decision vs. a default.)

class NoValue:
    pass


NotDefined = NoValue()


# **********************************************************************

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


# **********************************************************************
# Converts a UUID or string to a UUID, with error checking

def asUUID( id ):
    """Pass either a UUID or a string representation of one, get a UUID back."""
    if isinstance( id, uuid.UUID ):
        return id
    if not isinstance( id, str ):
        raise TypeError( f"asUUID requires a UUID or a str, not a {type(id)}" )
    return uuid.UUID( id )


# **********************************************************************
# A json.JSONEncodcer that convertes numpy types to regular python types,
#    that stringifies datetimes via iso
#
# DO NOT USE, INSTEAD USE <rob figure it out>

class NumpyAndUUIDJsonEncoder(json.JSONEncoder):
    """Encodes UUID to strings, also encodes numpy stuff to python things, and datetime to a string."""

    def default(self, obj):
        if isinstance( obj, np.integer ):
            return int( obj )
        if isinstance( obj, np.floating ):
            return float( obj )
        if isinstance( obj, np.bool_ ):
            return bool( obj )
        if isinstance( obj, np.ndarray ):
            return obj.tolist()
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, datetime.datetime ):
            return obj.isoformat()
        if isinstance(obj, datetime.date ):
            return obj.isoformat()
        return json.JSONEncoder.default(self, obj)


# **********************************************************************

def ensure_file_does_not_exist( filepath, delete=False ):
    """Check if a file exists.  Delete it, or raise an exception, if it does.

    Will always raise a FileExistsError if the file exists but isn't a normal file.

    Parameters
    ----------
    filepath: str or Path
       Path to the file
    delete: bool
       If True, will delete the file if it exists and is a regular
       file.  If False (default), will raise a FileExistsError
    """

    filepath = pathlib.Path( filepath )
    if filepath.exists():
        if not filepath.is_file():
            raise FileExistsError( f"{filepath} exists but is not a regular file" )
        if not delete:
            raise FileExistsError( f"{filepath} exists and delete is False" )
        else:
            filepath.unlink()


# **********************************************************************
# *sort of* check if something's a sequence
#
# strings and bytes are technically sequences in python, but this
# function treats them as not.

def is_actual_iterable( val ):
    if isinstance( val, collections.abc.Iterable ):
        if isinstance( val, (str, bytes )):
            return False
        else:
            return True
    else:
        return False


# **********************************************************************
# Pass any sequence other than a string or buytes, get back a list
#
# Pass any scalar, or a list, or bytes, get back [ val ]
#
# Optionally, can require that all elements of the returned list are strings.

def listify( val, require_string=False ):
    """Return a list version of val.

    If val is None, return None.  If val is an iterable (but not a str
    or bytes), return list(val).  Otherwise, return [val].

    Parameters
    ----------
    require_string: bool (default False)
       If true, then val must either be a sequence of strings or a string

    Returns
    -------
    list or None

    """

    if val is None:
        return val

    if isinstance( val, collections.abc.Iterable ):
        if isinstance( val, str ):
            return [ val ]
        elif isinstance( val, bytes ):
            if require_string:
                raise TypeError( "listify wants a string, you gave it bytes.  (use decode?)" )
            return [ val ]
        else:
            if require_string and ( not all( [ isinstance( i, str ) for i in val ] ) ):
                raise TypeError( 'listify: all elements of passed sequence must be strings.' )
            return list( val )
    else:
        if require_string and ( not isinstance( val, str ) ):
            raise TypeError( f'listify wants a string, not a {type(val)}' )
        return [ val ]


# **********************************************************************

def key_sorted_dict( d ):
    """Return a new dictionary with keys sorted.

    Any values that are themselves dictionaries will also have
    their keys sorted, recursively.

    Copies are made of any dictionary values, but not of anything else,
    so this is somewhere between a shallow and a deep copy.  (It's
    shallow, except where it can't be.)

    """

    if not isinstance( d, dict ):
        raise TypeError( "Must pass a dict, not a {type(d)}, to key_sorted_dict." )
    keys = list( d.keys() )
    keys.sort()
    return { k: key_sorted_dict(d[k]) if isinstance(d[k], dict) else d[k] for k in keys }


def scorch_the_earth( path, remove_root=True ):
    """Recursively remove everything inside and underneath path.  Use with care!"""

    path = pathlib.Path( path )
    if path.is_dir():
        for subpath in path.iterdir():
            if subpath.is_dir():
                scorch_the_earth( subpath, remove_root=True )
            else:
                subpath.unlink()
        if remove_root:
            path.rmdir()
    elif remove_root:
        path.unlink()


# **********************************************************************
# Pass a path, all empty directories underneath it are rmdired.

def remove_empty_directories(path, remove_root=True):
    """Recursively remove any empty directories in the given path.

    Parameters
    ----------
    path: str or pathlib.Path
        The directory to remove subdirectories from.  If not
        a directory, nothing happens.

    remove_root: bool
        If True, remove path as well if it is empty.
    """

    path = pathlib.Path(path)
    if path.is_dir():
        for subpath in path.iterdir():
            remove_empty_folders(subpath, remove_root=True)
        if remove_root and not any(path.iterdir()):
            path.rmdir()


def remove_empty_folders( *args, **kwargs ):
    """Backwards compatibility; use remove_empty_directories.  That's the Unix terminology.  Hell with GUIs."""
    remove_empty_directories( *args, **kwargs )


# **********************************************************************
# Convert string, JD, or JD to other things

def parse_dateobs( dateobs=None, output='datetime' ):
    """Parse the dateobs, that can be a float, string, datetime or Time object.

    The output is datetime by default, but can be any of the above types.
    If the dateobs is None, the current time will be returned.
    If int or float, will assume MJD (or JD if bigger than 2400000).

    Parameters
    ----------
    dateobs: None, astropy.time.Time,  datetime.date, datetime.datetime, float, or str
        The dateobs to parse.  If None, uses astropy.time.Time.now().
        If a date, uses UTC 00:00 on that date.  If a float, if it's
        >2,400,000 assumes it's a JD, otherwise assumes it's a MJD.  If
        the string "now", uses astropy.time.Time.now().  Any other
        string is fed to dateutil.parser.parse().  If you pass a string
        or datetime.datetime that is not timezone aware, this function
        assumes it's UTC.  (Does not think about TAI or the loss of leap
        seconds, so if that becomes important, a lot more thought is
        going to be required.  https://xkcd.com/2867/ )

    output: str, default 'datetime'
        Choose one of the output formats:
        'datetime' — returns a datetime.datetime object (tz aware in time zone UTC)
        'Time' — returns an astropy.time.Timeobject
        'float' — returns an mjd (as a float)
        'mjd' — returns an mjd (as a float)
        'str' — Returns an almost-ISO-6801 formatted string, NO time zone, space instead of T
        'strict' — Returns an actual ISO-6801 formatted string with time zone ("+00:00" at end)

    Returns
    -------
      datetime.datetime, astropy.time.Time, float or str

      QUIRK: if you pass an astropy.time.Time and output is 'Time', you
      get back exactly the same object you passed (not a copy).  This is
      probably what you wanted anyway.  Or probably it doesn't matter.
      Or maybe it's a disaster.  Whatever.  Be aware.

    """

    # Python *can* handle dates and times properly, but it's awkward.
    # Timezone-unaware datetimes are a nightmare, and that's often what
    # you get if you aren't careful.  astropy.time.Time does a bit
    # better, but still has flaws.  astropy.time.Time is always timezone
    # aware, and if you feed it a timezone-unaware datetime.datetime
    # object, it just assumes UTC.  Since this is what we want, use
    # astropy.time.Time as the lingua franca.  Convert everything to
    # that and back.  However, astropy.time.Time fails to parse some
    # perfectly legal ISO-8601 strings, and its isot property does not
    # include any time zone information.  So, sometimes we have to push
    # stuff through datetime.datetime.

    if dateobs is None:
        dateobs = Time.now()
    elif isinstance( dateobs, numbers.Real ):
        if dateobs > 2400000:
            dateobs = Time(dateobs, format='jd')
        else:
            dateobs = Time(dateobs, format='mjd')
    elif isinstance(dateobs, str):
        if dateobs == 'now':
            dateobs = Time.now()
        else:
            # Use dateutil.parser.parse() instead of the astropy.time.Time() constructor,
            #   because it handles more things.  E.g., "2026-11-03 07:40:00PST" is handled
            #   properly by dateutil.parser.parse(), whereas astropy.time.Time() chokes.
            #   Worse, astropy.time.Time can't handle "2026-11-03T07:40:00-08:00"
            #   which is straight-up ISO-8601.
            # astropy.time.Time will take non-timezone-aware datetimes and make them UTC.
            #   It will convert all others to UTC.
            dateobs = Time( dateutil.parser.parse( dateobs ) )
    elif isinstance( dateobs, datetime.datetime ):
        dateobs = Time( dateobs )
    elif isinstance( dateobs, datetime.date ):
        dateobs = Time( datetime.datetime.combine( dateobs, datetime.datetime.min.time() ) )
    elif not isinstance( dateobs, Time ):
        raise ValueError( f'Cannot parse dateobs of type {type(dateobs)}' )

    if output == 'datetime':
        return dateobs.to_datetime( timezone=datetime.UTC )
    elif output == 'Time':
        return dateobs
    elif output in ( 'float', 'mjd' ):
        return dateobs.mjd
    elif output == 'str':
        # Sadly, t.isot does not include a time zone in the string, so be more convoluted.
        return dateobs.to_datetime( timezone=datetime.UTC ).isoformat()
    else:
        raise ValueError( f'Unknown output type {output}' )


def parse_bool(text):
    """Check if a string of text that represents a boolean value is True or False."""
    if text is None:
        return False
    if isinstance(text, bool):
        return text
    elif text.lower() in ['true', 'yes', '1']:
        return True
    elif text.lower() in ['false', 'no', '0']:
        return False
    else:
        raise ValueError(f'Cannot parse boolean value from "{text}"')


def as_UUID( val, canbenone=True ):
    """Convert a string or None to a uuid.UUID

    Parameters
    ----------
       val : uuid.UUID, str, or None
         The UUID to be converted.  Will throw a ValueError if val isn't
         properly formatted.

       canbenone : bool, default True
         If True, when val is None this function returns None.  If
         False, when val is None, when val is None this function returns
         uuid.UUID(''00000000-0000-0000-0000-000000000000').

    Returns
    -------
      uuid.UUID or None

    """

    if val is None:
        if canbenone:
            return None
        else:
            return uuid.UUID( '00000000-0000-0000-0000-000000000000' )
    if isinstance( val, uuid.UUID ):
        return val
    else:
        return uuid.UUID( val )


def as_datetime( string ):
    r"""Convert a string to datetime.date with some error checking, allowing a null op.

    Doesn't do anything to take care of timezone aware vs. timezone
    unaware dates.  It probably should.  Dealing with that is always a
    nightmare.

    Parmeters
    ---------
      string : str or datetime.datetime
         The string to convert.  If a datetime.datetime, the return
         value is just this.  If none or an empty string ("^\\s*$"), will
         return None.  Otherwise, must be a string that
         dateutil.parser.parse can handle.

    Returns
    -------
      datetime.datetime or None

    """

    if string is None:
        return None
    if isinstance( string, datetime.datetime ):
        return string
    if not isinstance( string, str ):
        raise TypeError( f'Error, must pass either a datetime.datetime or a string to asDateTime, '
                         f'not a {type(string)}' )
    string = string.strip()
    if len(string) == 0:
        return None
    try:
        dateval = dateutil.parser.parse( string )
        return dateval
    except Exception as e:
        if hasattr( e, 'message' ):
            SCLogger.error( f'Exception in asDateTime: {e.message}\n' )
        else:
            SCLogger.error( f'Exception in asDateTime: {e}\n' )
        raise ValueError( f'Error, {string} is not a valid date and time.' )


def validate_integers( seq, return_list=False, strict=False ):
    if strict:
        if not all( isinstance( x, numbers.Integral ) for x in seq ):
            raise TypeError( f"Not all are integers: {seq}" )
        if return_list:
            return listify( seq )
        else:
            return np.array( seq, dtype=np.int32 )

    else:
        origarray = np.array( seq )
        intarray = np.array( np.floor( origarray + 0.5 ), dtype=np.int32 )
        # What is close enough?  Where this function is used is in looking
        # at image coordinates, making sure they are integers.  If we assume
        # images will never be bigger than 16384×16384, given that 32-bit
        # floats store 6-7 bits of precision, we can't be better than a
        # tenth of a pixel... but let's push it.  Really, though, the user
        # should have passed integers, so the comparison should be perfect,
        # but if they passed a floatified integer, those can be perfectly
        # represented up to 2²⁴=16,777,216.
        if not np.all( np.isclose( origarray, intarray, rtol=0., atol=0.01 ) ):
            raise TypeError( f"Not all of {seq} are integers" )
        if return_list:
            return [ int(x) for x in intarray ]
        else:
            return intarray


def env_as_bool(varname):
    """Parse an environmental variable as a boolean."""
    return parse_bool(os.getenv(varname))


def patch_image_overlap_limits( patchwid, x, y, imageshape ):
    """Do the annoying calculation of handling all the edge cases to figure out a patch and image overlap.

    Parameters
    ----------
      patchwid : int
        The size of the patch.  Must be odd.

      x, y : int
        The coordinates on the image that correspond to the center pixel of the patch

      imageshape : 2-element tuple of ints
        The shape of the image (ny, nx)

    Returns
    -------
       Two tuples of four integers: ( (px0, px1, py0, py1 ), ( ix0, ix1, iy0, iy1 ) )

       The first is are the limits on the patch that correspond to
       the limits on the image in the second tuple.  You probably want to do something like:

         image[ iy0:iy1, ix0:iy1 ] += patch[ py0:py1, px0:px1 ]

    """

    if any( [ not isinstance( i, numbers.Integral ) for i in [ patchwid, x, y ] ] ):
        raise TypeError( "patchwid, x, y must all be integers" )
    if ( ( not isinstance( imageshape, collections.abc.Sequence ) )
         or ( len(imageshape) !=2 )
         or ( any( [ not isinstance( i, numbers.Integral ) for i in imageshape ] ) )
        ):
        raise TypeError( "imageshape must be a 2-element tuple (or list) of integers" )

    if patchwid %2 == 0:
        raise ValueError( "Patchwid must be odd" )

    px0 = 0
    px1 = patchwid
    py0 = 0
    py1 = patchwid

    ix0 = x - patchwid // 2
    ix1 = ix0 + patchwid
    if ix0 < 0:
        px0 -= ix0
        ix0 = 0
    if ix1 > imageshape[1]:
        px1 -= ( ix1 - imageshape[1] )
        ix1 = imageshape[1]

    iy0 = y - patchwid // 2
    iy1 = iy0 + patchwid
    if iy0 < 0:
        py0 -= iy0
        iy0 = 0
    if iy1 > imageshape[0]:
        py1 -= ( iy1 - imageshape[0] )
        iy1 = imageshape[0]

    return ( (px0, px1, py0, py1), (ix0, ix1, iy0, iy1) )


def retry_with_sleep( func, sleepmin=0.1, sleept=0.5, sleepfac=2, sleepfuzz=0.1, sleepmax=32,
                      failmessage="to do the thing", exception_on_fail=True, retval_on_fail=None, randseed=None,
                      check_result=None, return_attr=None, good_returns=None, bad_returns=None,
                      badreturn_handler=None, accept_exceptions=Exception ):
    if not ( ( isinstance(accept_exceptions, type) and issubclass(accept_exceptions, Exception) ) or
             ( isinstance(accept_exceptions, tuple) and
               all( isinstance(i, type) and issubclass(i, Exception) for i in accept_exceptions ) )
            ):
        raise TypeError( "accept_exceptions must be a subclass of Exception, or a tuple of same" )

    failedatleastonce = False
    succeeded = False
    done = False
    rng = np.random.default_rng( randseed )
    t0 = time.monotonic()
    tries = 0
    while not done:
        try:
            tries += 1
            result = func()

            if check_result is not None:
                if not check_result( result ):
                    raise ValueError( "Unacceptable result.")

            if ( good_returns is not None ) or ( bad_returns is not None ):
                retval = result if return_attr is None else getattr( result, return_attr )
                try:
                    sretval = str(retval)
                except Exception:
                    sretval = ""
                if good_returns is not None:
                    if retval in good_returns:
                        done = True
                        succeeded = True
                    else:
                        if badreturn_handler is not None:
                            badreturn_handler( retval )
                        raise ValueError( f"Got return {sretval} {'that' if sretval=='' else 'which'} is not good" )
                elif retval in bad_returns:
                    if badreturn_handler is not None:
                        badreturn_handler( retval )
                    raise ValueError( f"Got bad return {sretval}" )

            else:
                done = True
                succeeded = True

            t1 = time.monotonic()

        except accept_exceptions as ex:
            t1 = time.monotonic()
            failedatleastonce = True
            if sleept > sleepmax:
                SCLogger.error( f"Repeated failures {failmessage} after {t1-t0:.2f}s and {tries} tries, giving up.  "
                                f"Last exception: {ex}" )
                done = True
            else:
                actualsleept = max( sleepmin, rng.normal(sleept, sleepfuzz * sleept) )
                SCLogger.warning( f"Failed {failmessage} after {tries} tries, "
                                  f"will sleep {actualsleept:.2f}s (nominally {sleept:.2f}s) and try again.  "
                                  f"Exception: {ex}" )
                time.sleep( actualsleept )
                sleept *= sleepfac

    if succeeded:
        if failedatleastonce:
            SCLogger.info( f"Succeeded {failmessage} after {t1-t0:.2f}s and {tries} tries." )
        return result

    else:
        if exception_on_fail:
            raise RuntimeError( f"Failed {failmessage} after {t1-t0:.2f}s and {tries} tries." )
        else:
            return retval_on_fail


def _reconstruct_commandline_canonical_option( action ):
    optstr = None
    if len( action.option_strings) > 0:
        for o in action.option_strings:
            # Try to keep the first one that starts with --
            optstr = o
            if ( len(o) > 1 ) and ( o[0:2] == '--' ):
                break
        if optstr is None:
            # by constructon
            raise RuntimeError( "This should never happen." )
        if re.search( r"[\s\'\"\\]", optstr ):
            raise ValueError( "Some of the option strings you sent to ArgumentParser.add_argument "
                              "have whitespace and/or quotes and/or backspaces in them!  "
                              "Why would you do that?!?!?" )
    return optstr


def reconstruct_commandline( argparser, args, executable=None,
                             envs=[], error_on_unknown_env=False,
                             showdefaults=False ):
    """Try to reconstruct a command line based on parsed args.

    Parameters
    ----------
      argparser: argparse.ArgumentParser
         The parser object that did the parsing.

      args: ...
         The thing that as returned by argparser.parse_args()

      executable: str, default None
         If not None, put this at the beginning of the returned command string

      envs: list, default []
         A list of key environment variables to output.
         SEECHANGE_CONFIG will always be prepended to this list (if it's
         defined).  Only those environment variables that actually exist
         in os.environ will be printed; set error_on_unknown_env=True if
         you want an exception raised if you ask for something that's
         not set.

      error_on_unknown_env: bool, default False
         If one of the environment variables passed in envs isn't
         actually defined (i.e. isn't in os.environ), normally it will
         be silently dropped from the output.  Set this parameter to
         True to trigger an exception instead.

      showdefaults: bool, default False
         Normally, if args.{option} is at the default value found in
         argparser, then {option} will not be included in the returned
         command string.  Set this to True to include everything.

    Returns
    -------
      str

        Intended for human consumption, not machine parsing.  Just log it.

    """

    def valprint( v ):
        if ( isinstance( v, str ) and '"' in v ):
            if "'" in v:
                raise RuntimeError( "This function is not sophisticated enough to cope with "
                                    "things specified on the command line that have both single "
                                    "and double quotes." )
            return f"'{v}'"
        else:
            return f'"{v}"'

    if ( 'SEECHANGE_CONFIG' not in envs ) and ( 'SEECHANGE_CONFIG' in os.environ ):
        envs.insert( 0, 'SEECHANGE_CONFIG' )

    strio = io.StringIO()
    if error_on_unknown_env and any( e not in os.environ for e in envs ):
        raise ValueError( f"You asked to print some env vars, but the following ones aren't defined: "
                          f"{set(envs) - set(os.environ.keys())}" )
    envs = [ e for e in envs if e in os.environ ]
    if len(envs) > 0:
        nlsp = "\n  "
        strio.write( f"\nKey environment variables:\n  "
                     f"{nlsp.join( f'{v}={valprint(os.getenv(v))}' for v in envs )}\n" )

    if executable is None:
        cmdline = ""
        spaces = "  "
    else:
        cmdline = executable
        spaces = "    "

    # I feel a little queasy using an underscore property of an object....
    for action in argparser._actions:
        if action.dest in args:
            val = getattr( args, action.dest )
            if ( ( val != action.default ) or
                    ( showdefaults and ( action.default is not None ) and
                        ( not isinstance( action.nargs, int ) or ( action.nargs > 0 ) )
                     )
                 ):
                if len(cmdline) > 0:
                    cmdline += f" \\\n{spaces}"
                optstr = _reconstruct_commandline_canonical_option( action )
                if optstr is not None:
                    cmdline += optstr
                    sp = " "
                else:
                    sp = ""

                if action.nargs in ( '*', '+' ):
                    for v in val:
                        cmdline += sp + valprint( v )
                        sp = " "
                elif action.nargs != 0:
                    cmdline += sp + valprint( val )

    if len( cmdline ) > 0:
        strio.write( f"\nCommand line:\n  {cmdline}\n" )

    return strio.getvalue()
