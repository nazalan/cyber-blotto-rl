"""CLI: python -m weis_blotto --help"""
import argparse
from . import data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    p=cmd.add_parser("prepare",help="Historical NVD + EPSS download and aggregation")
    p.add_argument("--start",required=True); p.add_argument("--end",required=True)
    p.add_argument("--output",required=True); p.add_argument("--cache",default="cache")
    p.add_argument("--window",type=int,default=30); p.add_argument("--top",type=int,default=30)
    p.add_argument("--aggregation",choices=["sum","mean"],default="sum")
    p.add_argument("--criticality",help="Optional CSV: vendor,weight (pre-specified asset weights)")
    p.add_argument("--snapshots",help="Directory of independently archived prior-day NVD JSON.gz snapshots")
    p.add_argument("--conservative",action="store_true",help="Exclude records modified after each decision date; biased subset, not historical reconstruction")
    p=cmd.add_parser("legacy",help="Import original repository data for diagnostics")
    p.add_argument("--root",default="../Dataset/battlefields"); p.add_argument("--output",required=True)
    p=cmd.add_parser("synthetic",help="Generate a diagnostic fixture, not evidence")
    p.add_argument("--output",required=True); p.add_argument("--days",type=int,default=100)
    p.add_argument("--seed",type=int,default=7)
    p=cmd.add_parser("run",help="Train and evaluate frozen policies")
    p.add_argument("--data",required=True); p.add_argument("--config",required=True)
    p.add_argument("--output",required=True); p.add_argument("--phase",choices=["validation","test"],required=True)
    p.add_argument("--allow-gaps",action="store_true"); p.add_argument("--allow-legacy",action="store_true")
    p.add_argument("--workers",type=int,default=1,help="Parallel CPU processes; default 1")
    p=cmd.add_parser("analyze",help="Paired block-bootstrap tables and figures")
    p.add_argument("--input",required=True); p.add_argument("--output",required=True)
    p.add_argument("--samples",type=int,default=1000); p.add_argument("--block",type=int,default=14)
    p.add_argument("--additions-only",action="store_true",help="Only corrected EPSS version and information/capacity tables")
    args=parser.parse_args()
    if args.command=="prepare":
        data.prepare(args.start,args.end,args.output,args.cache,window=args.window,
                     top=args.top,aggregation=args.aggregation,conservative=args.conservative,
                     criticality=args.criticality,snapshots=args.snapshots)
    elif args.command=="legacy":
        data.legacy(args.root,args.output)
    elif args.command=="synthetic":
        data.synthetic(args.output,args.days,args.seed)
    elif args.command=="run":
        from .experiment import run
        run(args.data,args.config,args.output,args.phase,args.allow_gaps,args.allow_legacy,args.workers)
    elif args.command=="analyze":
        from .analysis import summarize, summarize_additions
        fn=summarize_additions if args.additions_only else summarize
        fn(args.input,args.output,args.samples,args.block)


if __name__=="__main__":
    main()
