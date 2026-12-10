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
        rkWebUtil.text( hbox, "RA ≥" );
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
        rkWebUtil.text( hbox, "Objects with at least " );
        this.min_n_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_min_n",
                                                              "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " total detections with S/N ≥" );
        this.minsn_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_minsn",
                                                              "attributes": { "type": "text", "size": 4 } } );
        rkWebUtil.text( hbox, " and r/b ≥" );
        this.minrb_wid = rkWebUtil.elemaker( "input", hbox, { "id": "object_search_minrb",
                                                              "attributes": { "type": "text", "size": 4 } } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox", "margintopex" ] } );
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
                                                  "text": "No more than " } );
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
        let self = this;
        let promise;

        let provtag = this.provtagwid.value.trim();
        let objid = this.objectid.value.trim();

        if ( ( provtag.length == 0 ) || ( objid.length == 0 ) ) {
            window.alert( "Must provide both a provtag and an object" );
            return;
        }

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
            ltcv = new seechange.Lightcurve( this.context, data, {}, false );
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
    }
    
}

// **********************************************************************
// Make this into a module
export { }
