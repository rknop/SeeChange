import numbers

from seechange.models.provenance import CodeVersion
from seechange.pipeline.Parameters import Parameters
from seechange.util.util import NoValue


class ProcessObject:

    # Subclasses *must* define _process_name and _pars_class
    #
    # _pars_class is a Parameters subclass that holds parameters for this process
    # _process_name is a string which is the process that will *usually* go into provenances
    # _process_version is a tuple of three ints holding MAJOR, MINOR, and PATCH versions
    #   as per semantic versioning.  PATCH changes should never result in a change in any data produced,
    #   and can be changed without affecting provenances.  (Do this for bug fixes that allow additional
    #   things to complete, but that won't affect the results of anything that might already have
    #   completed.  Also for logging, etc.)  MINOR changes may result in some change in the
    #   data products, and may add to the API, but should not break the API (unless MAJOR=0).  MAJOR
    #   changes may result in change to data products and may also change the API.
    _pars_class = None
    _process_name = None
    _process_version = ( None, None, None )

    # Subclasses *may* define a __init_class__ class method, which will be called at class init.
    @classmethod
    def __class_init__( cls ):
        pass
    
    
    def __init_subclass__( cls, **kwargs ):
        if any( i is None for i in ( cls._process_name, cls._process_version ) ):
            raise ValueError( f"Class {cls.__name__} needs to define _process_name and _process_version" )
        if not ( issubclass( cls._pars_class, ( Parameters, NoValue ) ) ):
            raise TypeError( f"{cls.__name__}._pars_class must be a Parameters subclass or NoValue" )
        if not isinstance( cls._process_name, str ):
            raise TypeError( f"{cls.__name__}._process_name must be a string." )
        if ( ( not isinstance( cls._process_version, tuple ) ) or
             ( len( cls._process_version ) != 3 ) or
             ( any( not isinstance(i, numbers.Integral) for i in cls._process_version ) ) ):
            raise TypeError( f"{cls.__name__}._process_version must be a tuple of 3 ints" )

        if cls._process_name in CodeVersion.CODE_VERSION_DICT:
            raise ValueError( f"{cls.__name__} defines _process_name={cls._process_name}, but "
                              f"{cls._process_name} is already in CodeVersion.CODE_VERSION_DICT" )

        CodeVersion.CODE_VERSION_DICT[ cls._process_name ] = cls._process_version

        cls.__class_init__( cls )


    def __init__( self, pipeline=None, process_name=None, ignore_missing_config_values=True, **kwargs ):
        """Initialize a process object or a pipeline.

        All process objects should have this class as a superclass, and
        call super().__init__( **kwargs ) at the right time.  (Thought
        and understanding required to know what the right time is.)

        They must define static variables _pars_class and _process_name,
        and instance method run().

        Parameters
        ----------
          pipeline : Pipeline, default None
             The pipeline class that this process object will run as a part of.  If not None,
             it will look inside the config for that pipeline class to override base config
             for this process.

          process_name : str, default None
             The process name used for constructing provenances (and
             other things?).  Defaults to self._process_name, which is
             defined in the subclass definition.

          ignore_missing_config_values : bool, default True
             TODO

          **kwargs :
             Further parameters are passed on to the Paramters object
             for this process object.  They should all correspond to one
             of the defined paramters for the specific process object.

        """

        if self.__class__.__name__ == "ProcessObject":
            raise RuntimeError( "ProcessObject is abstract, only make subclasses." )

        if ( self._pars_class is None ) or ( self._process_name is None ):
            raise RuntimeError( f"{self.__class__.__name__} definition is broken; needs to define "
                                f"_pars_class and _process_name." )

        self.process_name = process_name if process_name is not None else self._process_name

        # Avoid circular imports
        from pipeline.pipeline import Pipeline
        if ( pipeline is not None ) and ( not isinstance( pipeline, Pipeline ) ):
            raise TypeError( f"pipeline must be None or a Pipeline object, not a {type(pipeline)}" )

        self.pipeline = pipeline

        if self._pars_class != NoValue:
            self.pars = self._pars_class()
            after = [ self.process_name, kwargs ]
            if ( ( pipeline is not None ) and
                 hasattr( pipeline, 'pars' ) and
                 hasattr( pipeline.pars, self.process_name )
                ):
                after.insert( 1, getattr( pipeline.pars, self.process_name ) )
            self.pars.merge_configs( after=after, ignore_missing_config_values=ignore_missing_config_values )
        elif len(kwargs) > 0:
            raise RuntimeError( f"Unknown arguments: {', '.join(k for k in kwargs.keys())}" )


    def __call__( self, *args, **kwargs ):
        self.run( *args, **kwargs )

    def run( self, *args, **kwargs ):
        raise NotImplementedError( f"{self.__class__.__name__} needs to implement run" )
