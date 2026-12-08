import csv
import re
from collections import Counter
from itertools import islice

LABEL = "text_evidence_label"
csv.field_size_limit(2**31 - 1)

def key(s):
    return re.sub("[^a-z0-9]", "", s.lower())

def rows(path):
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    import simplejson
                    yield simplejson.loads(line, use_decimal=True)
    else:
        with path.open(encoding="utf-8-sig") as f:
            import ijson
            first = next((c for c in iter(lambda: f.read(1), "") if not c.isspace()), "")
            if first != "[":
                raise ValueError("Expected JSON array of row objects")
            f.seek(0)
            yield from ijson.items(f, "item")
        return
def columns(path):
    ext = path.suffix.lower()
    if ext == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return next(csv.reader(f), [])
    if ext == ".parquet":
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).schema_arrow.names
    first = next(rows(path), {})
    if not isinstance(first, dict):
        raise ValueError("Expected JSON objects")
    return list(first)

def transform(name, src, claim_col, evidence_col, dest, audit, decide, limit):
    ext = src.suffix.lower()
    dest.parent.mkdir(parents=True,exist_ok=True)
    count = Counter()
    def label(row):
        result, status, quote = decide(row.get(claim_col), row.get(evidence_col))
        audit.writerow([name, sum(count.values())+1, result, status, quote])
        count[result or "Pending review"] += 1
        if sum(count.values()) % 100 == 0:
            print(f"{name}: {sum(count.values())} rows", flush=True)
        return result
    if ext == ".csv":
        with src.open(encoding="utf-8-sig",newline="") as a, dest.open("w",encoding="utf-8-sig",newline="") as b:
            reader = csv.DictReader(a)
            writer = csv.DictWriter(b,fieldnames=[*reader.fieldnames,LABEL])
            writer.writeheader()
            for row in islice(reader,limit):
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV row in {name}")
                row[LABEL] = label(row)
                writer.writerow(row)
    elif ext == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq
        reader = pq.ParquetFile(src)
        schema = reader.schema_arrow.append(pa.field(LABEL,pa.string()))
        used = 0
        with pq.ParquetWriter(dest,schema) as out:
            for batch in reader.iter_batches(batch_size=64):
                if limit is not None:
                    batch = batch.slice(0, min(batch.num_rows,limit-used))
                table = pa.Table.from_batches([batch])
                labels = [label(r) for r in table.select([claim_col,evidence_col]).to_pylist()]
                out.write_table(table.append_column(LABEL,pa.array(labels,type=pa.string())))
                used += len(labels)
                if used == limit:
                    break
    else:
        import simplejson
        with dest.open("w",encoding="utf-8") as out:
            if ext == ".json":
                out.write("[")
            for i,row in enumerate(islice(rows(src),limit)):
                if LABEL in row:
                    raise ValueError(f"Existing label in {name}")
                row[LABEL] = label(row)
                if i and ext == ".json":
                    out.write(",")
                out.write(simplejson.dumps(row,ensure_ascii=False,use_decimal=True)+"\n")
            if ext == ".json":
                out.write("]")
    return count

