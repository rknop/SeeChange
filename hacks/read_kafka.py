#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import io
import logging
import argparse
import pprint

import confluent_kafka
import fastavro


def main():
    logger = logging.getLogger("main")
    if not logger.hasHandlers():
        logout = logging.StreamHandler( sys.stderr )
        logger.addHandler( logout )
        formatter = logging.Formatter( '[%(asctime)s - %(levelname)s] - %(message)s',
                                       datefmt='%Y-%m-%d %H:%M:%S' )
        logout.setFormatter( formatter )
    # logger.propagate = False          # Look this up
    logger.setLevel( logging.INFO )

    parser = argparse.ArgumentParser( 'read_kafka.py',
                                      description="Read from a kafka stream.  Doesn't currently support auth.",
                                      formatter_class=argparse.ArgumentDefaultsHelpFormatter )
    parser.add_argument( 'server', help='kafka server' )
    parser.add_argument( 'topic', help='kafka topic' )
    parser.add_argument( 'groupid', help='group id to send to kafka server' )
    parser.add_argument( '-s', '--schema', default=None, help="Schema file if stream is schemaless" )
    parser.add_argument( '-n', '--num-alerts', default=1, type=int, help="Number of messages to consume" )
    parser.add_argument( '-i', '--max-iterations', default=10, type=int,
                         help="Try to consume at most this many times with a timeout of 1 before quitting." )
    parser.add_argument( '-e', '--echo-messages', default=False, action='store_true' )
    parser.add_argument( '-u', '--username', default=None, help='username for authentication' )
    parser.add_argument( '-p', '--password', default=None, help='password for authentication' )
    parser.add_argument( '-m', '--sasl-mechanism', default='SCRAM-SHA-512',
                         help="SASL method; use the default or maybe PLAIN.  Ignored if username is None." )
    args = parser.parse_args()

    schema = None
    if args.schema is not None:
        schema = fastavro.schema.load_schema( args.schema )

    config = { 'bootstrap.servers': args.server,
               'auto.offset.reset': 'earliest',
               'group.id': args.groupid
              }
    if args.username is not None:
        config.update( { 'security.protocol': 'SASL_SSL',
                         'sasl.mechanism': args.sasl_mechanism,
                         'sasl.username': args.username,
                         'sasl.password': args.password } )

    consumer = confluent_kafka.Consumer( config )
    
    consumer.subscribe( [ args.topic ] )

    done = False
    gotsome = False
    msgs = []
    i = 0
    while not done:
        newmsgs = consumer.consume( 100, timeout=1 )
        if gotsome and ( len(newmsgs) == 0 ):
            done = True
        if len( newmsgs ) > 0:
            msgs.extend( newmsgs )
            gotsome = True
        i += 1
        if i >= args.max_iterations:
            done = True

    sys.stderr.write( f"Got {len(msgs)} messages after {i} iterations" )

    if schema is not None:
        breakpoint()
        parsed = [ fastavro.schemaless_reader( io.BytesIO(m.value()), schema ) for m in msgs ]
    else:
        parsed = []
        for m in msgs:
            reader = fastavro.read.reader( io.BytesIO(m.vvalue()) )
            mess = [ m for m in reader ]
            parsed.append( mess[0] )

    if args.echo_messages:
        for i, p in enumerate( parsed ):
            print( "\nMessage {i}:" )
            pprint.pp( p, indent=2 )




# ======================================================================

if __name__ == "__main__":
    main()
