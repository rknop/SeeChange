// Handles both Measurements and DiaForcedPhot lightcurves

import { rkWebUtil } from "./rkwebutil.js";
import { seechange } from "./seechange_ns.js"
import { SVGPlot } from "./svgplot.js"
import { ImView } from "./imview.js"

// **********************************************************************

// **********************************************************************

seechange.Lightcurve = class
{
    static _n_lightcurves = 0;

    constructor( context, data, params={}, isforced=false )
    {
        if ( ! ImView.is_little_endian() ) {
            window.alert( "This webap doesn't work on a platform that's not little-endian." );
            return;
        }

        this.isforced = Boolean( isforced );
        this.idfield = this.isforced ? 'diaforcedphotid' : 'measurements_id';
        this.context = context;
        this.data = data;
        this.rendered = false;

        // This is a bit of a mess... it's the order of fields, merged between diaforcedphot and measurements
        //    returns.  this.props has the subset that's actually in data.
        let fmtdef = { 'digits': 4, 'fixedprecision': 2, 'expprecision': 3, 'nullok': true };
        this.propfmt = {
            'mjd': (data, i) => data.mjd[i].toFixed(5),
            'filter': (data, i) => data.filter[i],
            'flux_psf': (data, i) => ( rkWebUtil.floatToString( data.flux_psf[i], fmtdef ) + " ± " +
                                       rkWebUtil.floatToString( data.flux_psf_err[i], fmtdef ) ),
            'flux_aper_0': (data, i) => ( rkWebUtil.floatToString( data.flux_aper_0[i], fmtdef ) + " ± " +
                                          rkWebUtil.floatToString( data.flux_aper_0_err[i], fmtdef ) ),
            'flux_aper_n': (data, i) => ( rkWebUtil.floatToString( data.flux_aper_n[i], fmtdef ) + " ± " +
                                          rkWebUtil.floatToString( data.flux_aper_n_err[i], fmtdef ) ),
            'psfflags': (data, i) => "0x" + data.psfflags[i].toString(16),
            'psf_fit_flags': (data, i) => "0x" + data.psf_fit_flags[i].toString(16),
            'x': (data, i) => data.x[i].toFixed(2),
            'y': (data, i) => data.y[i].toFixed(2),
            'ra': (data, i) => data.ra[i].toFixed(5),
            'dec': (data, i) => data.dec[i].toFixed(5),
            'gfit_x': (data, i) => data.gfit_x[i].toFixed(2),
            'gfit_y': (data, i) => data.gfit_y[i].toFixed(2),
            'major_width': (data, i) => data.major_width[i].toFixed(2),
            'minor_width': (data, i) => data.minor_width[i].toFixed(2),
            'position_angle': (data, i) => data.position_angle[i].toFixed(1),
            'nbadpix': (data, i) => data.nbadpix[i].toString(),
            'negfrac': (data, i) => data.negfrac[i].toFixed(2),
            'negfluxfrac': (data, i) => data.negfluxfrac[i].toFixed(2),
            'is_bad': (data, i) => Boolean( data.is_bad[i] ).toString(),
            'rb': (data, i) => data.rb[i].toFixed(3),
            'newid': (data, i) => data.newid[i],
            'subid': (data, i) => data.subid[i],
            'warpedrefid': (data, i) => data.warpedrefid[i],
            'measurements_id': (data, i) => data.measurements_id[i]
        }
        this.prop_title = {
            'filter': 'filt',
            'flux_psf': 'f_psf',
            'flux_psf_err': 'σ_f_psf',
            'flux_aper_0': 'f_aper0',
            'flux_aper_0_err': 'σ_f_aper0',
            'psf_fit_flags': 'psfflags',
            'major_width': 'wid_maj',
            'minor_width': 'wid_min',
            'position_angle': 'posang',
            'nbadpix': 'nbad',
            'negfrac': 'n_rel<0',
            'netfluxfrac': 'f_rel<0',
            'warpedrefid': 'refid',
            'measurements_id': 'id'
        }
                                       
        this.props = [];
        for ( let prop in this.propfmt ) {
            if ( data.hasOwnProperty( prop ) ) {
                this.props.push( prop );
            }
        }
        
        // For convenience
        this.datadex = {};
        for ( let i = 0 ; i < data[this.idfield].length ; ++i ) {
            this.datadex[ data[this.idfield][i] ] = i;
        }

        let defaultparams = {
            // clipsize is only used for diaforcedphot; for measurements, the clips pre-exist
            "provtag": null,
            "clipsize": 41,
            "oversamp": 3,
            "zscale_new_contrast": 0.1,
            "zscale_sub_contrast": 0.1
        }
        Object.assign( this, defaultparams );
        Object.assign( this, params );

        this.div = rkWebUtil.elemaker( "div", null, { "classes": [ "vbox", "grow1" ] } );
        this.clipcache = {};
        this.clippromise = {};
        this.clips_photid = null;
        this.imviewcache = {};
        this.imagepromise = {};
        this.ordinal = seechange.Lightcurve._n_lightcurves;
        seechange.Lightcurve._n_lightcurves += 1;
    }

    render()
    {
        if ( this.rendered ) return;
        this.rendered = true;
        
        let self = this;

        let hdrtext = this.isforced ? "DIA Forced Photometry for " : "Detections for ";
        rkWebUtil.elemaker( "h2", this.div, { "text": hdrtext + this.data.objname
                                              + " ( " + this.data.objid + " )" } );

        let hbox = rkWebUtil.elemaker( "div", this.div, { "classes": [ "hbox", "grow1" ] } );
        this.ltcvdiv = rkWebUtil.elemaker( "div", hbox, { "classes": [ "mostlyborder", "mmargin", "padex",
                                                                       "flexfitcontent", "scrolly",
                                                                       "vbox", "grow1" ] } );
        this.cutoutsdiv = rkWebUtil.elemaker( "div", hbox, { "classes": [ "mostlyborder", "padex", "scrolly",
                                                                          "flexfitcontent", "vbox", "grow0" ] } );
        this.imagediv = rkWebUtil.elemaker( "div", hbox, { "classes": [ "mostlyborder", "mmargin", "padex", "vbox",
                                                                        "flexfitcontent", "selfstretch", "grow1" ] } );

        // ****************************************
        // ltcvdiv

        this.svgplot = new SVGPlot.Plot( { "name": "ltcv-" + this.data.objid,
                                           "divid": "ltcv-svgplot-" + this.data.objid,
                                           "showerrbar": true,
                                           "manuallimits": true,
                                           "xtitle": "MJD",
                                           "ytitle": "Flux (nJy)"
                                         } );
        this.svgplot.addClickListener( (info) => { self.click_on_svgplot(info) } );
        this.ltcvdiv.appendChild( this.svgplot.topdiv );

        this.apervspsf = rkWebUtil.elemaker( "select", this.svgplot.buttonbox,
                                             { "change": (e) => { self.update_datasets(); } } );
        rkWebUtil.elemaker( "option", this.apervspsf, { "text": "PSF photometry",
                                                        "attributes": { "value": "psf", "selected": 1 } } );
        rkWebUtil.elemaker( "option", this.apervspsf, { "text": "Aperture Photometry",
                                                        "attributes": { "value": "aperture" } } );

        let filterorder = [ 'u', 'b', 'v', 'g', 'r', 'i', 'z', 'y' ]
        let filtercolors = { 'u': "#8800cc",
                             'b': "#0000cc",
                             'v': "#88cc00",
                             'g': "#00cc00",
                             'r': "#cc0000",
                             'i': "#cc8800",
                             'z': "#884400",
                             'y': "#442200" }
        let filters = new Set();
        for ( let filt of this.data.filter ) {
            filters.add( filt );
            if ( ! filterorder.includes( filt ) ) {
                filterorder.push( filt );
                filtercolors[filt] = "#000000";  // TODO, be better
            }
        }

        this.filters = [];
        this.filtercheckboxes = {};
        this.psfphotids = {};
        this.aperphotids = {};
        this.psfphotdexen = {};
        this.aperphotdexen = {};
        this.psfsets = {};
        this.apersets = {};
        this.phottype = "psf";
        for ( let filt of filterorder ) {
            if ( filters.has( filt ) ) {
                this.filters.push( filt )
                this.psfphotids[filt] = [];
                this.aperphotids[filt] = [];
                this.psfphotdexen[filt] = [];
                this.aperphotdexen[filt] = [];
                let psf_x = [];
                let psf_y = [];
                let psf_dy = [];
                let aper_x = [];
                let aper_y = [];
                let aper_dy = [];
                let psf_pointdata = [];
                let aper_pointdata = [];
                for ( let i in this.data.mjd ) {
                    if ( this.data.filter[i] == filt ) {
                        if ( ( this.data.hasOwnProperty('psfflags') && this.data.psfflags[i] ) ||
                             ( this.data.hasOwnProperty('psf_fit_flags') && this.data.psf_fit_flags[i] ) ) {
                            // Bad point, do not use
                        } else {
                            psf_x.push( this.data.mjd[i] );
                            psf_y.push( this.data.flux_psf[i] );
                            psf_dy.push( this.data.flux_psf_err[i] );
                            this.psfphotids[filt].push( this.data[this.idfield][i] );
                            this.psfphotdexen[filt].push( i );
                            psf_pointdata.push( { 'id': this.data[this.idfield][i], 'dex': i } );
                        }
                        if ( this.data.hasOwnProperty('aperflags_0') && this.data.aperflags_0[i] ) {
                            // Bad point, do not use
                        } else {
                            aper_x.push( this.data.mjd[i] );
                            aper_y.push( this.data.flux_aper_0[i] );
                            aper_dy.push( this.data.flux_aper_0_err[i] );
                            this.aperphotids[filt].push( this.data[this.idfield][i] );
                            this.aperphotdexen[filt].push( i );
                            aper_pointdata.push( { 'id': this.data[this.idfield][i], 'dex': i } );
                        }
                    }
                }
                this.psfsets[filt] = new SVGPlot.Dataset( { 'x': psf_x, 'y': psf_y, 'dy': psf_dy,
                                                            'pointdata': psf_pointdata, linewid: 0,
                                                            'color': filtercolors[filt] } );
                this.apersets[filt] = new SVGPlot.Dataset( { 'x': aper_x, 'y': aper_y, 'dy': aper_dy,
                                                             'pointdata': aper_pointdata, linewid: 0,
                                                             'color': filtercolors[filt] } );
                this.svgplot.addDataset( this.psfsets[filt] );

                rkWebUtil.elemaker( "span", this.svgplot.buttonbox, { "text": "   " } );
                let checkboxid = this.idfield + "-" + this.ordinal + "-checkbox-" + filt;
                this.filtercheckboxes[filt] = rkWebUtil.checkbox( this.svgplot.buttonbox,
                                                                  { "attributes": { "checked": 1 },
                                                                    "change": (e) => { self.update_datasets() },
                                                                    "id": checkboxid,
                                                                    "text": filt,
                                                                    "classes": [ "bold" ],
                                                                    "style": { "color": filtercolors[filt] }
                                                                  } );
            }
        }

        this.svgplot.redraw();

        // ****************************************
        // cutouts div

        this.clipboxes = {};
        this.clipcanvases = {};
        this.dispsize = Math.round( this.clipsize * this.oversamp );
        let tab = rkWebUtil.elemaker( "table", this.cutoutsdiv );
        for ( let which of [ "new", "ref", "sub" ] ) {
            let tr = rkWebUtil.elemaker( "tr", tab, { "classes": [ "vcenter" ] } );
            rkWebUtil.elemaker( "th", tr, { "text": which } );
            let td = rkWebUtil.elemaker( "td", tr );
            this.clipboxes[which] = rkWebUtil.elemaker( "div", td, { "classes": [ "mostlyborder", "padex",
                                                                                  "content-box" ] } );
            this.clipboxes[which].style.poition = "relative";
            this.clipboxes[which].style.width = this.dispsize.toString() + "px";
            this.clipboxes[which].style.height = this.dispsize.toString() + "px";
            this.clipcanvases[which] = rkWebUtil.elemaker( "canvas", this.clipboxes[which],
                                                           { "attributes": { "width": this.dispsize,
                                                                             "height": this.dispsize
                                                                           },
                                                             "classes": [ "clipcanvas" ],
                                                             "click": (e) => { self.click_on_thumbnail(which) }
                                                           } );
            this.clipcanvases[which].style.width = this.dispsize.toString() + "px";
            this.clipcanvases[which].style.height = this.dispsize.toString() + "px";
        }

        let div = rkWebUtil.elemaker( "div", this.cutoutsdiv, { "classes": [ "scrollauto", "width100p",
                                                                             "grow1", "shrink1" ] } );
        tab = rkWebUtil.elemaker( "table", div, { "classes": [ "borderless", "margintopem", "font75" ] } );
        this.cliptabcells = {};
        
        let tr;
        for ( let prop of this.props ) {
            tr = rkWebUtil.elemaker( "tr", tab );
            let title = this.prop_title.hasOwnProperty(prop) ? this.prop_title[prop] : prop;
            rkWebUtil.elemaker( "th", tr, { "classes": [ "right" ], "text": title + ": " } );
            this.cliptabcells[prop] = rkWebUtil.elemaker( "td", tr );
        }
        tr = rkWebUtil.elemaker( "tr", tab );
        // Hurm... looks like font size % is relative to what it would have been
        //   if there were no font-size already specified... so doing font75 here
        //   will make it .75 * .75 = 56.25%
        this.cliptabcells['id'] = rkWebUtil.elemaker( "td", tr, { "attributes": { "colspan": 2 },
                                                                  "classes": [ "font75" ] } );

        // ****************************************
        // image div

        this.imview = new ImView( { 'parent_div': this.imagediv,
                                    'show_image_name': false,
                                    'show_image_selector': true,
                                    'show_group_selector': true,
                                    'group_header': "Point:",
                                    'display_name_in_group_selector': true,
                                    'sort_group_selector': true,
                                    'display_name_in_image_selector': false,
                                    'show_copy_zoom_button': true,
                                    'copy_zoom_checked_default': true,
                                    'show_copy_stretch_button': true,
                                    'copy_stretch_checked_default': true,
                                    'group_change_callback': (group) => { self.imview_group_change( group.name ) }
                                  } );

        for ( let i=0 ; i < this.data.mjd.length ; ++i ) {
            let photid = this.data[ this.idfield ][i];
            let displayname = "MJD " + this.data.mjd[i].toFixed(4) + " - " + this.data.filter[i];
            let group = this.imview.add_group( { 'name': photid, 'displayname': displayname }, false, true );
            let ids = { 'sub': this.data.subid[i], 'new': this.data.newid[i], 'ref': this.data.warpedrefid[i] };
            for ( let name in ids ) {
                let getter = this.context._image_data_getter( "image_data/imgid=" + ids[name] +
                                                              "/bgsub=1/provtag=" + this.provtag );
                let imgname = group.add_image( { 'name': name,
                                                 'data_getter': getter,
                                                 'start_with_group_zoom': true,
                                                 'start_with_group_stretch': true
                                               } );
                group.images[imgname].add_regionset( { "name": photid + "-" + name,
                                                       "stroke": "#c00000",
                                                       "shape": "box",
                                                       "size": 5,
                                                       "x": [ this.data.x[i] ],
                                                       "y": [ this.data.y[i] ]
                                                     } );
            }
        }
    }

    update_datasets()
    {
        this.photttype = this.apervspsf.value;
        let sets = ( this.photttype == "psf" ) ? this.psfsets : this.apersets;
        let filts = [];
        for ( let filt of Object.keys(this.filtercheckboxes) ) {
            if ( this.filtercheckboxes[filt].checked ) filts.push( filt );
        }

        this.svgplot.clear( false );
        for ( let filt of filts ) {
            this.svgplot.addDataset( sets[filt] );
        }
        this.svgplot.redraw();
    }

    update_imview( photid, which=null )
    {
        let self = this;

        if ( which === null ) {
            let curim = this.imview.current_image;
            which = ( curim === null ) ? 'sub' : curim.name;
        }

        if ( ( this.imview.curent_group !== null ) && ( this.imview.current_group.name == photid ) &&
             ( this.imview.current_image !== null ) && ( this.imview.current_image.name == which ) )
            // Nothing to do
            return;

        let dex = this.datadex[ photid ];
        let displayname = "MJD " + this.data.mjd[dex].toFixed(4) + " - " + this.data.filter[dex];
        let group = this.imview.add_group( { 'name': photid, 'displayname': displayname }, false, true );
        this.imview.set_current_image( group, which, true );
        this.imview.render_image();
    }

    click_on_svgplot( info )
    {
        this.select_thumbnails( info.pointdata.id );
        this.update_imview( info.pointdata.id );
    }

    imview_group_change( photid )
    {
        // This callback will get called with the default group when the imview is first created;
        //   try to detect that.
        if ( ! this.datadex.hasOwnProperty( photid ) ) return;

        this.select_thumbnails( photid );

        let i = this.datadex[ photid ];
        let filt = this.data.filter[ i ];
        let setdex = this.filters.indexOf( filt );
        let pointdex = -1;
	if ( this.phottype == "psf" )
            pointdex = this.psfphotids[ filt ].indexOf( photid );
        else
            pointdex = this.aperphotids[ filt ].indexOf( photid );
        pointdex = ( pointdex >= 0 ) ? pointdex : null;
        this.svgplot.highlight( setdex, pointdex );
    }

    select_thumbnails( photid )
    {
        // TODO : update highlight on svgplot !!!

        let self = this;
        let i = this.datadex[ photid ];

        let clipsdone = false;
        if ( this.clipcache.hasOwnProperty( photid ) ) {
            this.show_thumbnails( this.clipcache[ photid ] );
            clipsdone = true;
        }
        if ( ! clipsdone ) {
            let promise = null;
            if ( this.clippromise.hasOwnProperty( photid ) ) {
                promise = this.clippromise[ photid ];
            }
            if ( promise === null ) {
                if ( this.isforced) {
                    promise = this.context.connector.httpPromise( "diaforcedphotclips/" + photid + "/" + this.clipsize,
                                                                  null, false );
                } else {
                    promise = this.context.connector.httpPromise( "cutoutsformeasurements/" + photid, null, false );
                }
            }
            this.clippromise[ photid ] = promise;
            promise.then( (data) => self.receive_thumbnails(data, photid, self.clipsize) );
        }

        // Data table
        for ( let prop of this.props ) {
            this.cliptabcells[ prop ].innerHTML = this.propfmt[ prop ]( this.data, i );
        }
    }

    receive_thumbnails( data, photid, default_clipsize )
    {
        let dv = new DataView( data );
        let clipsize = dv.getUint16( 0, true );
        if ( default_clipsize != clipsize ) {
            // We expect this to be the same for forced photometry
            // For measurements, the clips are all pre-saved
            if ( this.isforced ) {
                window.alert( "Error: expected clipsize " + default_clipsize + " doesn't match what we got back: "
                              + clipsize );
                return;
            } else {
                console.log( "Note: expected clipsize " + default_clipsize + " doesn't match actual clip size: "
                             + clipsize );
            }
        }
        let clipsq = clipsize * clipsize;
        let newdata = new Float32Array( dv.buffer, 4, clipsq );
        let refdata = new Float32Array( dv.buffer, 4 + 4 * clipsq, clipsq );
        let subdata = new Float32Array( dv.buffer, 4 + 8 * clipsq, clipsq );
        let tmp = ImView.zsc_limits( newdata, this.zscale_new_contrast );
        let newmin = tmp[0];
        let newmax = tmp[1];
        tmp = ImView.zsc_limits( subdata, this.zscale_sub_contrast );
        let submin = tmp[0];
        let submax = tmp[1];

        this.clipcache[ photid ] = {
            'photid': photid,
            'clipsize': clipsize,
            'new': newdata,
            'ref': refdata,
            'sub': subdata,
            'newmin': newmin,
            'newmax': newmax,
            'submin': submin,
            'submax': submax
        };

        this.show_thumbnails( this.clipcache[ photid ] );
    }

    show_thumbnails( clips )
    {
        this.clips_photid = clips['photid'];
        let newdata = clips['new'];
        let refdata = clips['ref'];
        let subdata = clips['sub'];
        let clipsize = clips['clipsize'];

        let oversamp = this.dispsize / clipsize;
        let newctx = this.clipcanvases['new'].getContext( "2d", { 'alpha': false } );
        let refctx = this.clipcanvases['ref'].getContext( "2d", { 'alpha': false } );
        let subctx = this.clipcanvases['sub'].getContext( "2d", { 'alpha': false } );
        // Uint8ClampedArray initializes the data to 0
        let newdisp = newctx.createImageData( this.dispsize, this.dispsize );
        let refdisp = refctx.createImageData( this.dispsize, this.dispsize );
        let subdisp = subctx.createImageData( this.dispsize, this.dispsize );
        let new32 = new Uint32Array( newdisp.data.buffer );
        let ref32 = new Uint32Array( refdisp.data.buffer );
        let sub32 = new Uint32Array( subdisp.data.buffer );
        // Remember that astronomical images think the lower-left is (0, 0),
        //    whereas browsers think the upper-left is (0, 0)
        for ( let y = 0 ; y < clipsize ; ++y ) {
            let starty = Math.round( (clipsize - y - 1) * oversamp );
            let nexty = Math.round( (clipsize - y) * oversamp );
            if ( nexty <= starty ) continue;
            if ( nexty > this.dispsize ) nexty = this.dispsize;
            for ( let x = 0 ; x < clipsize ; ++x ) {
                let startx = Math.round( x * oversamp );
                let nextx = Math.round( (x+1) * oversamp );
                if ( nextx <= startx ) continue;
                if ( nextx > this.dispsize ) nextx = this.dispsize;

                let dex = y * clipsize + x;
                let newbval = ImView.float_to_byte( newdata[dex], clips.newmin, clips.newmax );
                let refbval = ImView.float_to_byte( refdata[dex], clips.newmin, clips.newmax );
                let subbval = ImView.float_to_byte( subdata[dex], clips.submin, clips.submax );

                for ( let dispy = starty ; dispy < nexty ; ++dispy ) {
                    for ( let dispx = startx ; dispx < nextx ; ++dispx ) {
                        let off = ( dispy * this.dispsize ) + dispx;
                        // This assumes little-endian order; the 0xff000000 is the most significant
                        //   byte, and is the alpha value.
                        new32[ off ] = 0xff000000 | ( newbval << 16 ) | ( newbval << 8 ) | newbval;
                        ref32[ off ] = 0xff000000 | ( refbval << 16 ) | ( refbval << 8 ) | refbval;
                        sub32[ off ] = 0xff000000 | ( subbval << 16 ) | ( subbval << 8 ) | subbval;
                    }
                }
            }
        }
        newctx.putImageData( newdisp, 0, 0 );
        refctx.putImageData( refdisp, 0, 0 );
        subctx.putImageData( subdisp, 0, 0 );
    }

    click_on_thumbnail( which )
    {
        if ( this.clips_photid === null ) return;
        this.update_imview( this.clips_photid, which );
    }
}
