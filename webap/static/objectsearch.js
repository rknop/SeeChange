import { rkWebUtil } from "./rkwebutil.js";
import { seechange } from "./seechange_ns.js";
import "./lightcurve.js";

// **********************************************************************

seechange.ObjectSearch = class
{
    constructor( context )
    {
        this.context = context;
        this.div = rkWebUtil.elemaker( "div", null, { 'id': 'objectsearchdiv',
                                                      'classes': [ "grow1", "vbox" ] } );

        this.objectpromises = {};
        this.objectlightcurves = {};
    }

    render()
    {
        let self = this;
        let p, button, hbox, tophbox, vbox, tab, tr, td;

        tophbox = rkWebUtil.elemaker( "div", this.div, { "classes": [ "hbox", "grow0", "shrink0" ] } );

        vbox = rkWebUtil.elemaker( "div", tophbox, { "classes": [ "vbox", "subdiv" ] } );
        this.provtagwid = new seechange.ProvTagWid( this.context, "objectsearch", { "parent": vbox } );

        tab = rkWebUtil.elemaker( "table", vbox, { "classes": [ "borderless" ] } );
        tr = rkWebUtil.elemaker( "tr", tab );
        td = rkWebUtil.elemaker( "td", tr );
        button = rkWebUtil.button( td, "Show Object ", function() { self.show_object(); } );
        td = rkWebUtil.elemaker( "td", tr );
        this.objectid = rkWebUtil.elemaker( "input", td,
                                            { "id": "object_search_show_object",
                                              "attributes": { "type": "text",
                                                              "size": 24 } } );
        tr = rkWebUtil.elemaker( "tr", tab );
        td = rkWebUtil.elemaker( "td", tr );
        td = rkWebUtil.elemaker( "td", tr );
        rkWebUtil.text( td, "(name or id)" );

        p = rkWebUtil.elemaker( "p", vbox );
        button = rkWebUtil.button( p, "Search for Objects ", () => { self.object_search() } );
        rkWebUtil.text( p, " based on critera to right" );

        vbox = rkWebUtil.elemaker( "div", tophbox, { "classes": [ "vbox", "subdiv" ] } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox" ] } );
        rkWebUtil.text( hbox, "• RA ≥" );
        this.minra_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_minra",
                                                              "attributes": { "type": "text", "size": 9 } } );
        rkWebUtil.text( hbox, " ≤" );
        this.maxra_wid =rkWebUtil.elemaker( "input", hbox, { "id": "object_search_maxra",
                                                             "attributes": { "type": "text", "size": 9 } } );
        rkWebUtil.text( hbox, "      Dec ≥" );
        this.mindec_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_mindec",
                                                               "attributes": { "type": "text", "size": 9 } } );
        rkWebUtil.text( hbox, " ≤" );
        this.maxdec_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_maxdec",
                                                               "attributes": { "type": "text", "size": 9 } } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox", "margintopex" ] } );
        rkWebUtil.text( hbox, "• Objects with at least " );
        this.min_n_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_min_n",
                                                              "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " total detections with S/N ≥" );
        this.minsn_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_minsn",
                                                              "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " and r/b ≥" );
        this.minrb_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_minrb",
                                                              "attributes": { "type": "text", "size": 4 } } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox", "margintopex" ] } );
        rkWebUtil.text( hbox, "• " );
        this.lastdays_or_between = rkWebUtil.select( hbox, [ "lastdays", "between" ], "lastdays",
                                                     (e) => {
                                                         if ( self.lastdays_or_between.value == "lastdays" ) {
                                                             this.betweenspan.style.display = "none";
                                                             this.lastdaysspan.style.display = "inline";
                                                         } else {
                                                             this.betweenspan.style.display = "inline";
                                                             this.lastdaysspan.style.display = "none";
                                                         }
                                                     },
                                                     { "lastdays": "In the last ",
                                                       "between": "Between MJD " } );
        this.lastdaysspan = rkWebUtil.elemaker( "span", hbox );
        this.lastdays_wid = rkWebUtil.elemaker( "input", this.lastdaysspan,
                                                { "id": "object_search_lastdays",
                                                  "attributes": { "type": "text", "size": 3 } } );
        rkWebUtil.text( this.lastdaysspan, " days" );
        this.betweenspan = rkWebUtil.elemaker( "span", hbox );
        this.betweenspan.style.display = "none";
        this.include_mjd0_wid = rkWebUtil.elemaker( "input", this.betweenspan,
                                                    { "id": "object_search_include_mjd0",
                                                      "attributes": { "type": "text", "size": 8 } } );
        rkWebUtil.text( this.betweenspan, " and " );
        this.include_mjd1_wid = rkWebUtil.elemaker( "input", this.betweenspan,
                                                    { "id": "object_search_include_mjd1",
                                                      "attributes": { "type": "text", "size": 8 } } );
        
        rkWebUtil.text( hbox, ", at least " );
        this.include_min_n_wid = rkWebUtil.elemaker( "input", hbox,
                                                     { "id": "object_search_include_min_n",
                                                       "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " detections with S/N ≥" );
        this.include_minsn_wid = rkWebUtil.elemaker( "input", hbox,
                                                     { "id": "object_search_include_minsn",
                                                       "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " and r/b ≥" );
        this.include_minrb_wid = rkWebUtil.elemaker( "input", hbox,
                                                     { "id": "object_search_include_minrb",
                                                       "attributes": { "type": "text", "size": 4 } } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox", "margintopex" ],
                                                  "text": "• No more than " } );
        this.exclude_max_n_wid = rkWebUtil.elemaker( "input", hbox,
                                                     { "id": "object_search_exclude_max_n",
                                                       "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " detections with S/N ≥" );
        this.exclude_minsn_wid = rkWebUtil.elemaker( "input", hbox,
                                                     { "id": "object_search_exclude_minsn",
                                                       "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " and r/b ≥" );
        this.exclude_minrb_wid = rkWebUtil.elemaker( "input", hbox,
                                                     { "id": "object_search_exclude_minrb",
                                                       "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " before MJD " );
        this.exclude_mjd0_wid = rkWebUtil.elemaker( "input", hbox,
                                                    { "id": "object_search_exclude_mjd0",
                                                      "attributes": { "type": "text", "size": 8 } } );
        rkWebUtil.text( hbox, " or after MJD " );
        this.exclude_mjd1_wid = rkWebUtil.elemaker( "input", hbox,
                                                    { "id": "object_search_exclude_mjd1",
                                                      "attributes": { "type": "text", "size": 8 } } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox", "margintopex" ],
                                                  "text": "Sort by: " } );
        this.orderbywid = rkWebUtil.select( hbox, [ 'maxn', 'minn', 'minra', 'maxra', 'mindec', 'maxdec',
                                                    'minminmjd', 'maxminmjd', 'minmaxmjd', 'maxmaxmjd',
                                                    'minmag', 'maxmag', 'minsnr', 'maxsnr',
                                                    'minn_in_window', 'maxn_in_window',
                                                    'minn_out_window', 'maxn_out_window' ],
                                            'maxn', null,
                                            { 'maxn': "# detections max to min",
                                              'minn': "# detections min to max",
                                              'minra': "RA min to max",
                                              'maxra': "RA max to min",
                                              'mindec': "Dec min to max",
                                              'maxdec': "Dec max to min",
                                              'minminmjd': "earliest MJD min to max",
                                              'maxminmjd': "earliest MJD max to min",
                                              'minmaxmjd': "latest MJD min to max",
                                              'maxmaxmjd': "latest MJD max to min",
                                              'minmag': "magnitude bright to dim",
                                              'maxmag': "magnitude dim to bright",
                                              'maxsnr': "S/N max to min",
                                              'minsnr': "S/N min to max",
                                              'maxn_in_window': "# detections in include window, max to min",
                                              'minn_in_window': "# detections in include window, min to max",
                                              'minn_out_window': "# detections outside exclude window, min to max",
                                              'maxn_out_window': "# detections outside exclude window, max to min"
                                            } );
        rkWebUtil.elemaker( "span", hbox, { "text": "Number returned per page: ",
                                            "classes": [ "marginleftem" ] } )
        this.limitwid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_limit",
                                                             "attributes": { "type": "text", "size": 5, "value": 100 },
                                                             "change": (e) => {
                                                                 let i = parseInt( self.limitwid.value.trim(), 10 );
                                                                 if ( Number.isNaN(i) || ( i > 200 ) )
                                                                     self.limitwid.value = "200";
                                                                 else if ( i < 10 )
                                                                     self.limitwid.value = "10";
                                                             }
                                                           } );
                                                                 
        this.tabbed = new rkWebUtil.Tabbed( this.div );
        this.tabbed.div.id = 'objectsearch_tabbed';

        this.objlistdiv = new rkWebUtil.EmptiableDiv( "div", null,
                                                      { "id": "objectsearch_tab_objlist",
                                                        "classes": [ "vbox", "grow1" ],
                                                        "text": "(Nothing loaded)",
                                                        "textclasses": [ "loading" ] } );
        this.tabbed.addTab( "objlist", "Object List", this.objlistdiv.div, true );

        this.objdiv = new rkWebUtil.EmptiableDiv( "div", null,
                                                  { "id": "objectsearch_tab_object",
                                                    "classes": [ "vbox", "grow1" ],
                                                    "text": "(Nothing loaded)",
                                                    "textclasses": [ "loading" ] } );
        this.tabbed.addTab( "object", "Lightcurve", this.objdiv.div, false );

        this.thumbdiv = new rkWebUtil.EmptiableDiv( "div", null,
                                                    { "id": "objectsearch_tab_thumbs",
                                                      "classes": [ "vbox", "grow1" ],
                                                      "text": "(Not implemented)",
                                                      "textclasses": [ "bad" ] } );
        this.tabbed.addTab( "thumbs", "Thumbnails", this.thumbdiv.div, false );
        
    }


    show_object()
    {
        let provtag = this.provtagwid.value.trim();
        let objid = this.objectid.value.trim();
        if ( ( provtag.length == 0 ) || ( objid.length == 0 ) ) {
            window.alert( "Must provide both a provtag and an object" );
            return;
        }
        this.request_object( provtag, objid );
    }

    request_object( provtag, objid )
    {
        let self = this;
        let promise;

        this.requested_object = { provtag, objid };
        this.tabbed.selectTab( "object" );

        if ( ( this.objectlightcurves.hasOwnProperty( provtag ) ) &&
             ( this.objectlightcurves[provtag].hasOwnProperty( objid ) )
           ) {
            rkWebUtil.wipeDiv( this.objdiv.div );
            this.objdiv.div.appendChild( this.objectlightcurves[ provtag ][ objid ].div );
            this.objectlightcurves[ provtag ][ objid ].render();
        }
        else {
            this.objdiv.reset( { "text": "Loading detections for object " + objid +
                                 " in provtag " + provtag + "..." } );
            
            if ( ! this.objectpromises.hasOwnProperty( provtag ) ) {
                this.objectpromises[provtag] = {};
            }
            
            if ( this.objectpromises[provtag].hasOwnProperty( objid ) ) {
                promise = this.objectpromises[provtag][objid];
            }
            else {
                promise = this.context.connector.httpPromise( "/allmeasurementsforobj/" +
                                                              encodeURIComponent( objid ) + "/" +
                                                              encodeURIComponent( provtag ) );
                this.objectpromises[provtag][objid] = promise;
            }
            let req = this.requested_object;
            promise.then( (data) => { self.actually_show_object( data, req === self.requested_object ) },
                          (omg) => { let objp = self.objectpromises[provtag];
                                     if ( objp !== undefined ) delete objp[objid];
                                     if ( req === self.requested_object) {
                                         this.objdiv.reset(
                                             { "text": ( "Failed to load object measurements, status: " + omg.status +
                                                         "; error: " + omg.error ),
                                               "classes": [ "bad" ] } );
                                     }
                                     console.log( "Failed to load object measurements, status: " + omg.status +
                                                  "; error: " + omg.error + "; url=" + omg.url +
                                                  "; text=\n" + omg.text ) }
                        ).catch( (error) => {
                            if ( req === self.requested_object) {
                                this.objdiv.reset(
                                    { "text": ( "Error loading or rendering lightcurve for object " + objid +
                                                " and provtag " + provtag + ": " + error ),
                                      "classes": [ "bad" ] } );
                            }
                        } );
        }
    }


    actually_show_object( data, iscurrent )
    {
        let ltcv = this.objectlightcurves[ data.provtag ]?.[ data.objid ];
        if ( ltcv === undefined ) {
            ltcv = new seechange.Lightcurve( this.context, data, { 'provtag': data.provtag }, false );
            if ( ! this.objectlightcurves.hasOwnProperty( data.provtag ) ) {
                this.objectlightcurves[ data.provtag ] = {}
            }
            this.objectlightcurves[ data.provtag ][ data.objid ] = ltcv;
            this.objectlightcurves[ data.provtag ][ data.objname ] = ltcv;
        }
        if ( iscurrent ) {
            rkWebUtil.wipeDiv( this.objdiv.div );
            this.objdiv.div.appendChild( ltcv.div );
            ltcv.render();
        }
    }

    object_search()
    {
        let nullifempty = (x) => ( ( x.value === null ) || ( x.value.trim().length == 0 ) ) ? null : x.value.trim();
        let params = { 'provtag': this.provtagwid.value.trim(),
                       'minra': nullifempty( this.minra_wid ),
                       'maxra': nullifempty( this.maxra_wid ),
                       'mindec': nullifempty( this.mindec_wid ),
                       'maxdec': nullifempty( this.maxdec_wid ),
                       'min_n': nullifempty( this.min_n_wid ),
                       'minsn': nullifempty( this.minsn_wid ),
                       'minrb': nullifempty( this.minrb_wid ),
                       'include_min_n': nullifempty( this.include_min_n_wid ),
                       'include_minsn': nullifempty( this.include_minsn_wid ),
                       'include_minrb': nullifempty( this.include_minrb_wid ),
                       'exclude_max_n': nullifempty( this.exclude_max_n_wid ),
                       'exclude_minsn': nullifempty( this.exclude_minsn_wid ),
                       'exclude_minrb': nullifempty( this.exclude_minrb_wid ),
                       'exclude_mjd0': nullifempty( this.exclude_mjd0_wid ),
                       'exclude_mjd1': nullifempty( this.exclude_mjd1_wid ),
                       'limit': parseInt( this.limitwid.value.trim(), 10 ),
                       'orderby': this.orderbywid.value
                     }

        if ( this.lastdays_or_between.value == 'lastdays' ) {
            params.include_mjd1 = null;
            if ( this.lastdays_wid.value.trim().length == 0 ) {
                params.include_mjd0 = null;
            } else {
                let dt = parseFloat( this.lastdays_wid.value );
                if ( Number.isNaN( dt ) ) {
                    window.alert( "Error parsing " + this.lastdays_wid.value + " as a number" );
                    return;
                }
                // Claude tells me the Unix epoch is MJD 40587, and Date.now() is milliseconds since the epoch.
                params.include_mjd0 = Date.now() / 86400000 + 40587 - dt;
            }
        }
        else {
            params.include_mjd0 = nullifempty( this.include_mjd0_wid );
            params.include_mjd1 = nullifempty( this.include_mjd1_wid );
        }
        
        this.update_object_list( params );
    }

    update_object_list(params)
    {
        let self = this;
        this.tabbed.selectTab( "objlist" );
        this.objlistdiv.reset( { "text": "Searching for objects...", "classes": [ "loading" ] } );
        
        let promise = this.context.connector.httpPromise( "objectsearch", params );
        this.curpromise = promise;
        this.curpromise.then(
            (data) => {
                if ( self.curpromise == promise ) {
                    self.curpromise = null;
                    self.show_object_list(data);
                }
            },
            (e) => {
                if ( self.curpromise == promise ) {
                    console.log( "/objectsearch with params " + e.params +
                                 "returned status " + e.status +", error " + e.error +
                                 ", text:\n" + e.text );
                    self.objlistdiv.reset( { "text": ( "Error searching for objects; status " + e.status +
                                                       "; error " + e.error ),
                                             "classes": [ "bad" ] } );
                    self.curpromise = null;
                }
            }
        ).catch( (e) => {
            if ( promise == self.curpromise ) {
                self.objlistdiv.reset(
                    { "text": "Error searching for objects: " + e,
                      "classes": [ "bad" ] } );
                self.curpromise = null;
            }
        } );
    }

    show_object_list( data )
    {
        let self = this;
        let params = { ...data.params };
        let objects = { ...data.objects };
        let div, ul, p;
        
        rkWebUtil.wipeDiv( this.objlistdiv.div );

        p = rkWebUtil.elemaker( "p", this.objlistdiv.div,
                                { "text": objects.object_id.length + " objects, limit " + params.limit +
                                  ", offset " } );
        this.offsetwid = rkWebUtil.elemaker( "input", p, { "attributes": { "type": "input",
                                                                           "value": params.offset },
                                                           "change": (e) => {
                                                               let p = {...params};
                                                               p.offset = parseInt( self.offsetwid.value.trim(), 10 );
                                                               self.update_object_list( p );
                                                           }
                                                         } );
        if ( ( params.limit !== null ) && ( objects.object_id.length >= params.limit ) ) {
            rkWebUtil.button( p, "Next " + params.limit,
                              (e) => {
                                  let p = {...params};
                                  p.offset = parseInt( p.offset )
                                  p.offset += parseInt( p.limit );
                                  self.update_object_list( p );
                              },
                              [ "marginleftem" ] );
        }
        if ( ( params.offset > 0 ) && ( params.limit !== null ) ) {
            rkWebUtil.button( p, "Previous " + params.limit,
                              (e) => {
                                  let p = {...params};
                                  p.offset -= p.limit;
                                  if ( p.offset < 0 ) p.offset = 0;
                                  self.update_object_list( p );
                              },
                              [ "marginleftem" ] );
        }

        rkWebUtil.elemaker( "br", p );
        ul = rkWebUtil.elemaker( "ul", null );
        for ( let param in params )
            rkWebUtil.elemaker( "li", ul, { "text": param + " : " + params[param] } );
        rkWebUtil.hideOrShowButton( p, ul, " search parameters", false );
        p.appendChild( ul );
        ul.style.display = "none";
        
        let allfields = [ 'name', 'ra', 'dec', 'n', 'minmag', 'maxsnr', 'nfilters',
                          'n_in_window', 'minmag_in_window', 'maxsnr_in_window', 'nfilters_in_window',
                          'n_out_window', 'minmag_out_window', 'maxsnr_out_window' ];
        let fields = [];
        for ( let field of allfields ) {
            if ( objects.hasOwnProperty( field ) ) fields.push( field );
        }

        const radecfields = new Set( [ 'ra', 'dec' ] );
        const intfields = new Set( [ 'n', 'nfilters', 'n_in_window', 'nfilters_in_window', 'n_out_window' ] );
        const magfields = new Set( [ 'minmag', 'minmag_in_window', 'minmag_out_window' ] );
        const snrfields = new Set( [ 'maxsnr', 'maxsnr_in_window', 'maxsnr_out_window' ] );
        
        let rowrenderer = (data, fields, i) => {
            let tr = rkWebUtil.elemaker( "tr", null );
            for ( let field of fields ) {
                if ( field === 'name' ) {
                    let td = rkWebUtil.elemaker( "td", tr );
                    rkWebUtil.elemaker( "a", td, { "text": data.name[i],
                                                   "click": (e) => {
                                                       self.request_object(params.provtag, data.object_id[i]); },
                                                   "classes": [ "link" ] } );
                }
                else if ( intfields.has( field ) ) {
                    rkWebUtil.elemaker( "td", tr, { "text": data[field][i] } );
                }
                else if ( radecfields.has( field ) ) {
                    rkWebUtil.elemaker( "td", tr, { "text": ( data[field][i] == null
                                                              ? '—'
                                                              : data[field][i].toFixed(4) ) } );
                }
                else if ( magfields.has( field ) ) {
                    rkWebUtil.elemaker( "td", tr, { "text": ( data[field][i] == null
                                                              ? '—'
                                                              : data[field][i].toFixed(2) ) } );
                }
                else if ( snrfields.has( field ) ) {
                    rkWebUtil.elemaker( "td", tr, { "text": rkWebUtil.floatToString( data[field][i],
                                                                                     { 'digits': 3,
                                                                                       'nullok': true } ) } );
                }
                else {
                    rkWebUtil.elemaker( "td", tr, { "text": "???", "classes": [ "bad" ] } );
                }
            }
            return tr;
        }
                
        
        div = rkWebUtil.elemaker( "div", this.objlistdiv.div, { "classes": [ "scrolltablewrapper" ] } );
        let tab = new rkWebUtil.SortableTable( objects, fields, rowrenderer,
                                               { 'colorclasses': [ 'bgfade', 'bgwhite' ],
                                                 'headrrowclasses': [ 'scrolltableheader' ],
                                                 'hdrs': { 'n': 'n_det',
                                                           'nfilters': 'nfilt',
                                                           'n_in_window': 'n_in',
                                                           'minmag_in_window': 'mmin_in',
                                                           'maxsnr_in_window': 'snmax_in',
                                                           'nfilters_in_window': 'nfilt_in',
                                                           'n_out_window': 'n_out',
                                                           'minmag_out_window': 'mmin_out',
                                                           'maxsnr_out_window': 'snmax_out',
                                                         }
                                               } );
        div.appendChild( tab.table );
    }


}

// **********************************************************************
// Make this into a module
export { }
