"""Local MOCHEG text-evidence annotation CLI."""
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import tarfile
import zipfile
from pathlib import Path

from tables import LABEL, columns, key, transform

ARCHIVE = "mocheg_with_tweet_2023_03.tar.gz"


def prepare(source, work, archive):
    if source.is_dir():
        print("Using existing dataset:", source)
        return
    if archive is None:
        from huggingface_hub import hf_hub_download
        archive = Path(hf_hub_download("Barry-Menglong-Yao/mocheg", ARCHIVE,
                       repo_type="dataset", local_dir=work / "downloads"))
    stat = archive.stat()
    stamp = hashlib.sha256(str((archive.resolve(), stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()[:12]
    tmp = source.with_name(source.name + ".extracting-" + stamp)
    tmp.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile() or member.isdir():
                tar.extract(member, tmp, filter="data")
            else:
                raise ValueError(f"Unsupported archive entry: {member.name}")
    tmp.rename(source)
    print("Extracted:", source)


def inventory(source, overrides):
    mapping = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".csv",".json",".jsonl",".parquet"}:
            continue
        name = path.relative_to(source).as_posix()
        try:
            cols = columns(path)
        except (ValueError, UnicodeError) as exc:
            if name in overrides:
                raise
            print("Unmapped:", name, str(exc)[:100])
            continue
        claims = [c for c in cols if key(c) in {"claim","claimtext","statement"}]
        ev = [c for c in cols if key(c) in {"evidence","textevidence","evidencetext","evidencesnippet","evidenceparagraph"}]
        pair = overrides.get(name)
        if pair is None and len(claims) == len(ev) == 1:
            pair = [claims[0], ev[0]]
        if pair:
            if len(pair)!=2 or not set(pair)<=set(cols) or LABEL in cols or len(cols)!=len(set(cols)):
                raise ValueError(f"Invalid mapping or existing label: {name} {cols}")
            mapping[name] = pair
        print("LABEL" if pair else "COPY",name,pair or cols[:16])
    if {name for name, pair in overrides.items() if pair} - set(mapping) or not mapping:
        raise ValueError("Set exact table paths and column names in mapping.json. Inspect headers above.")
    return mapping


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def annotate(source, work, mapping, pilot, labeler):
    stage = work / ("pilot" if pilot else "full")
    stage.mkdir(exist_ok=True)
    manifest = stage / "manifest.json"
    manifest.unlink(missing_ok=True)
    report = {"source":str(source), "tables":{}}
    db = sqlite3.connect(work/"predictions.sqlite")
    try:
        db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT)")
        def decide(claim, evidence):
            if not all(isinstance(v,str) and v.strip() for v in (claim,evidence)):
                return None,"missing or non-text input",""
            data = json.dumps([labeler.identity,claim,evidence],ensure_ascii=False)
            ident = hashlib.sha256(data.encode()).hexdigest()
            cached = db.execute("SELECT result FROM cache WHERE key=?",(ident,)).fetchone()
            if cached:
                return json.loads(cached[0])
            result = labeler.predict(claim,evidence)
            with db:
                db.execute("INSERT INTO cache VALUES (?,?)",(ident,json.dumps(result)))
            return result
        with (stage/"audit.csv").open("w",newline="",encoding="utf-8-sig") as log:
            audit = csv.writer(log)
            audit.writerow(["table","row_1based","label","status","quote_or_response"])
            for name,(claim,evidence) in mapping.items():
                src, dest = source/name, stage/"tables"/name
                counts = transform(name,src,claim,evidence,dest,audit,decide,20 if pilot else None)
                report["tables"][name] = {"input":digest(src),"output":digest(dest),"counts":counts}
                print(name,dict(counts),flush=True)
        temp = manifest.with_suffix(".partial")
        temp.write_text(json.dumps(report,indent=2),encoding="utf-8")
        temp.replace(manifest)
    finally:
        db.close()


def export(source, work):
    stage = work/"full"
    report = json.loads((stage/"manifest.json").read_text(encoding="utf-8"))
    if str(source)!=report["source"]:
        raise ValueError("Full run belongs to another source.")
    for name,entry in report["tables"].items():
        if digest(source/name)!=entry["input"] or digest(stage/"tables"/name)!=entry["output"]:
            raise ValueError(f"Input or labeled table changed: {name}. Rerun full.")
    target = work/"MOCHEG_complete_labeled.zip"
    partial = target.with_suffix(".partial")
    with zipfile.ZipFile(partial,"w",allowZip64=True,strict_timestamps=False) as out:
        for path in source.rglob("*"):
            name = path.relative_to(source).as_posix()
            if name in report["tables"]:
                out.write(stage/"tables"/name,name,compress_type=zipfile.ZIP_DEFLATED)
            else:
                out.write(path,name)
    with zipfile.ZipFile(partial) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"CRC failed: {bad}")
    os.replace(partial,target)
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","inspect","pilot","full","export"])
    parser.add_argument("--source",type=Path,default=Path("data/mocheg"))
    parser.add_argument("--work",type=Path,default=Path("runs"))
    parser.add_argument("--archive",type=Path,help="Existing tar.gz for prepare")
    parser.add_argument("--mapping",type=Path,default=Path("mapping.json"))
    args = parser.parse_args()
    source,work = args.source.resolve(),args.work.resolve()
    if source==work or source in work.parents:
        parser.error("--work must be outside the dataset tree")
    work.mkdir(parents=True,exist_ok=True)
    from filelock import FileLock
    with FileLock(str(work/"run.lock"),timeout=0):
        if args.command=="prepare":
            prepare(source,work,args.archive)
        elif not source.is_dir():
            parser.error("Run prepare first or supply --source pointing to the extracted dataset")
        elif args.command=="export":
            export(source,work)
        else:
            mapping = inventory(source,json.loads(args.mapping.read_text(encoding="utf-8")))
            if args.command!="inspect":
                from model import Labeler
                annotate(source,work,mapping,args.command=="pilot",Labeler())


if __name__=="__main__":
    main()
