import { rkWebUtil } from "./rkwebutil.js";
import { seechange } from "./seechange_ns.js"
import { SVGPlot } from "./svgplot.js"
import { ImView } from "./imview.js"
import "./lightcurve.js"

// **********************************************************************

seechange.DiaForcedPhotSearch = class
{
    constructor( context )
    {
        this.context = context;
        this.div = rkWebUtil.elemaker( "div", null, { "classes": [ "vbox", "grow1" ],
                                                      'id': 'diaforcedphotsearchdiv' } );
        this.ltcv_divs = {};
    }

    render()
    {
        let self = this;
        let hbox, box, vbox, p;

        vbox = rkWebUtil.elemaker( "div", this.div, { "classes": [ "vbox", "padex", "xmargin",
                                                                   "mostlyborder", "grow0" ] } );

        this.provtagwid = new seechange.ProvTagWid( this.context, "diaforcedphot", { "parent": vbox } );

        hbox = rkWebUtil.elemaker( "div", vbox, { "classes": [ "hbox", "grow0" ] } );

        vbox = rkWebUtil.elemaker( "div", hbox, { "classes": [ "vbox", "padex", "xmargin", "mostlyborder" ] } );
        p = rkWebUtil.elemaker( "p", vbox, { "text": "Show lightcurve for object:" } );
        rkWebUtil.elemaker( "br", p );
        this.ltcvid = rkWebUtil.elemaker( "input", p, { "id": "diaforcedphot_ltcvid",
                                                        "attributes": { "type": "text", "size": 36} } );
        rkWebUtil.elemaker( "br", p );
        rkWebUtil.button( p, "Show Object", () => { self.show_lightcurve_for_widget_object(); } );

        vbox = rkWebUtil.elemaker( "div", hbox, { "classes": [ "vbox", "padex", "xmargin", "mostlyborder" ] } );
        rkWebUtil.elemaker( "p", vbox, { "text": "(Searching not implemented yet; for now:)" } );
        rkWebUtil.button( vbox, "Show Them All!!!!!1!11!!1one11!!", (e) => { self.list_all_objs() } );

        this.ltcv_parent_div = rkWebUtil.elemaker( "div", this.div, { "classes": [ "vbox", "grow1" ] } );
    }

    list_all_objs() {
        let self = this;
        let provtag = this.provtagwid.value;
        let promise = this.context.connector.httpPromise( "objswithdiaforcedphot/" + provtag );
        promise.then( (data) => { self.list_objects(data, provtag) } );
    }

    list_objects( data, provtag ) {
        let self = this;

        rkWebUtil.wipeDiv( this.ltcv_parent_div );
        rkWebUtil.elemaker( "h3", this.ltcv_parent_div, ( "All objects in provtag " + provtag
                                                          + " with dia_forced_photometry" ) );
        let tab = rkWebUtil.elemaker( "table", this.ltcv_parent_div, { "classes": [ "selfstart" ] } );
        let tr = rkWebUtil.elemaker( "tr", tab );
        rkWebUtil.elemaker( "th", tr, "Name" );
        rkWebUtil.elemaker( "th", tr, "RA" );
        rkWebUtil.elemaker( "th", tr, "Dec" );

        for ( let i in data.name ) {
            tr = rkWebUtil.elemaker( "tr", tab );
            rkWebUtil.elemaker( "td", tr, { "text": data.name[i],
                                            "click": (e) =>{ self.show_lightcurve_for_object(data._id[i]) },
                                            "classes": [ "link" ] } );
            rkWebUtil.elemaker( "td", tr, data.ra[i].toFixed(4) );
            rkWebUtil.elemaker( "td", tr, data.dec[i].toFixed(4) );
        }
    }


    show_lightcurve_for_widget_object()
    {
        let objid = this.ltcvid.value.trim();
        this.show_lightcurve_for_object( objid );
    }

    show_lightcurve_for_object( objid )
    {
        // TODO checkif we already have this in ltcv_divs
        let self = this;
        let provtag = this.provtagwid.value;
        rkWebUtil.wipeDiv( this.ltcv_parent_div );
        rkWebUtil.elemaker( "h3", this.ltcv_parent_div, { "text": "Loading...",
                                                          "classes": [ "loading" ] } );
        this.context.connector.sendHttpRequest( "diaforcedphotforobj/" + objid + "/" + provtag, {},
                                                (data) => { self.actually_show_lightcurve( data ); } );
    }


    actually_show_lightcurve( data )
    {
        let ltcv = new seechange.Lightcurve( this.context, data, { 'provtag': data.provtag }, true );
        this.ltcv_divs[ data.provtag + "/" + data.objid ] = ltcv.div;
        rkWebUtil.wipeDiv( this.ltcv_parent_div );
        this.ltcv_parent_div.appendChild( ltcv.div );
        ltcv.render();
    }

}
