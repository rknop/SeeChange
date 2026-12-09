import { rkWebUtil } from "./rkwebutil.js";
import { seechange } from "./seechange_ns.js";
import "lightcurve.js";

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
        let p, button, hbox, vbox, topvbox;

        hbox = rkWebUtil.elemaker( "div", this.div, { "classes": [ "hbox", "grow0", "shrink0" ] } );

        vbox = rkWebUtil.elemaker( "div", hbox, { "classes": [ "vbox", "hmargin" ] } );
        this.provtagwid = new seechange.ProvTagWid( this.context, "exposuresearch", { "parent": vbox } );
        p = rkWebUtil.elemaker( "p", vbox );
        button = rkWebUtil.button( p, "Show Object ", function() { self.show_object(); } );
        this.objectid = rkWebUtil.elemaker( "input", p,
                                            { "id": "object_search_show_object",
                                              "attributes": { "type": "text",
                                                              "size": 36 } } );
        rkWebUtil.text( p, " (name or id)" );

        p = rkWebUitl.elemaker( "p", vbox );
        button = rkWebUtil.button( p, "Search for Objects ", () => { window.alert( "Search not implemetned." ) } );
        rkWebUtil.text( p, " based on critera to right" );

        this.tabbed = new rkWebUtil.Tabbed( this.subdiv );
        this.tabbed.div.id = 'objectsearch_tabbed';

        this.objlistdiv = new rkWebUtil.EmptiableDiv( "div", null,
                                                      { "id": "objectsearch_tab_objlist",
                                                        "classes": [ "vbox", "grow1" ],
                                                        "text": "(Nothing loaded)",
                                                        "textclasses": [ "loading" ] } );
        this.tabbed.addTab( "objlist", "Object List", this.objlistdiv, true );

        this.objdiv = new rkWebUtil.EmptiableDiv( "div", null,
                                                  { "id": "objectsearch_tab_object",
                                                    "classes": [ "vbox", "grow1" ],
                                                    "text": "(Nothing loaded)",
                                                    "textclasses": [ "loading" ] } );
        this.tabbed.addTab( "object", "Lightcurve", this.objdiv, false );

        this.thumbdiv = new rkWebUtil.EmptiableDiv( "div", null,
                                                    { "id": "objectsearch_tab_thumbs",
                                                      "classes": [ "vbox", "grow1" ],
                                                      "text": "(Not implemented)",
                                                      "textclasses": [ "error" ] } );
        this.tabbed.addTab( "thumbs", "Thumbnails", this.thumbdiv, false );
        
    }


    show_object()
    {
        let self = this;
        let promise;

        let provtag = this.provtagwid.value;
        let objid = this.objectid.value;

        this.tabbed.selectTab( "object" )

        if ( ( this.objectlightcurves.hasOwnProperty( provtag ) ) &&
             ( this.objectlightcurves[provtag].hasOwnProperty( objid ) )
           ) {
            rkWebUtil.wipeDiv( this.objdiv.div );
            this.objdiv.div.appendChild( this.objectlightcurves[ provtag ][ objid ] );
        }
        else {
            this.objdiv.reset( "Loading detections for object " + objid + " in provtag " + provtag + "..." );
            
            if ( ! this.objectpromises.hasOwnProperty( provtag ) ) {
                this.objectpromises[provtag] = {};
            }
            
            if ( this.objectpromises[provtag].hasOwnProperty( objid ) ) {
                promise = this.objectpromises[provtag][objid];
            }
            else {
                promise = this.context.connector.httpPromise( "/allmeasurementsforobj/" + objid + "/" + provtag );
                this.objectpromises[provtag][objid] = promise;
            }
            
            promise.then( (data) => self.actually_show_object( data ),
                          (omg) => { window.alert( "Failed to load object measurements, status: " + omg.status +
                                                   "\nerror: " + omg.error );
                                     console.log( "Failed to load object measurements, status: " + omg.status +
                                                  "; error: " + omg.error + "; url=" + omg.url +
                                                  "; text=\n" + omg.text ) } )
        }
    }


    actually_show_object( data )
    {
        let ltcv = new seechange.Lightcurve( this.context, data, {}, false );
        if ( ! this.objectlightcurves.hasOwnProperty( data.provtag ) ) {
            this.objectlightcurves[ data.provtag ] = {}
        }
        this.objectlightcurves[ data.provtag ][ data.objid ] = ltcv;
        this.objectlightcurves[ data.provtag ][ data.objname ] = ltcv;
        rkWebUtil.wipeDiv( this.objdiv.div );
        this.objdiv.div.appendChild( ltcv.div );
        ltcv.render();
    }
    
}

// **********************************************************************
// Make this into a module
export { }
