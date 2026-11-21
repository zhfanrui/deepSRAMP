from . import utils
from .preprocess import *
from .model import *
from .train import *
from .data import *
from .inference import inference, inference_wrapper, TranscriptDB

import argparse


def main():
    parser = argparse.ArgumentParser(description='deepSRAMP: mammalian m6A site prediction')
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser('predict', help='predict m6A sites of the transcripts in a FASTA file')
    p.add_argument('--fasta', required=True, help='query FASTA (one or more transcripts)')
    p.add_argument('--db', required=True, help='mature-transcript database prefix, e.g. db/hg38_mature')
    p.add_argument('--model', required=True, help='model prefix, e.g. model/deepsramp_mature')
    p.add_argument('--out', required=True, help='output CSV')
    p.add_argument('--device', default=None, help='cuda / cpu (default: cuda if available)')
    p.add_argument('--nonbr', action='store_true', help='ignore known m6A sites of the database (no neighbour labels)')
    p.set_defaults(func=inference_wrapper)
    args = parser.parse_args()
    args.func(args)
