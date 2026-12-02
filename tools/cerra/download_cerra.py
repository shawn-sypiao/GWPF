"""Download or extract CERRA 75 m winds on the verified native grid cells."""
import argparse
from calendar import monthrange
import fcntl
from datetime import date, timedelta
import json
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
DATASET = "reanalysis-cerra-height-levels"
HOURS = list(range(0,24,3))


def fields(path, product, limit=None):
    """Yield native messages with their issue time and lead, then release each handle."""
    import eccodes as ec

    with Path(path).open("rb") as stream:
        count = 0
        while limit is None or count < limit:
            msg = ec.codes_grib_new_from_file(stream)
            if msg is None:
                break
            try:
                lead = ec.codes_get(msg, "endStep")
                var = ec.codes_get(msg, "shortName")
                if (ec.codes_get(msg, "level") != 75 or var not in ("ws", "wdir")
                    or ec.codes_get(msg, "typeOfLevel") != "heightAboveGround"
                    or ec.codes_get(msg, "stepUnits") != 1
                    or (lead != 0 if product == "analysis" else lead not in range(1, 7))):
                    continue
                day = str(ec.codes_get(msg, "dataDate"))
                hour, minute = divmod(ec.codes_get(msg, "dataTime"), 100)
                stamp = f"{day[:4]}-{day[4:6]}-{day[6:]}T{hour:02d}:{minute:02d}"
                yield msg, stamp, lead, var
                count += 1
            finally:
                ec.codes_release(msg)


def request(day,product,*,end=None):
    end = end or day
    if day > end or (day.year, day.month) != (end.year, end.month):
        raise ValueError("A CDS request must stay within one calendar month")
    req = dict(variable=["wind_speed","wind_direction"],height_level=["75_m"],
               product_type=[product],data_type=["reanalysis"],year=[str(day.year)],
               month=[f"{day.month:02d}"],day=[f"{d:02d}" for d in range(day.day, end.day + 1)],
               time=[f"{hour:02d}:00" for hour in HOURS],data_format="grib")
    if product == "forecast":
        req["leadtime_hour"] = list(map(str,range(1,7)))
    return req


def days_between(start, end):
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def windows(start, end, chunk_days):
    while start <= end:
        month_end = start.replace(day=monthrange(start.year, start.month)[1])
        last = min(end, month_end, start + timedelta(days=chunk_days - 1))
        yield start, last
        start = last + timedelta(days=1)


def field_keys(day, product):
    return [(f"{day}T{h:02d}:00", lead, var) for h in HOURS
            for lead in ([0] if product == "analysis" else range(1, 7)) for var in ("wdir", "ws")]


def extract_fields(grib, days, product, ids, grid_hash):
    import eccodes as ec
    rows = {}
    expected = {key for day in days for key in field_keys(day, product)}
    for msg,stamp,lead,var in fields(grib,product):
        key = (stamp,lead,var)
        if key not in expected:
            continue
        if key in rows or ec.codes_get(msg,"md5GridSection")!=grid_hash:
            raise ValueError(f"Duplicate field or mismatched native grid: {key}")
        a = np.asarray(ec.codes_get_double_elements(msg,"values",ids.tolist()), dtype=np.float32)
        if ec.codes_get(msg,"bitmapPresent"):
            a[a==ec.codes_get(msg,"missingValue")] = np.nan
        rows[key] = a.astype("f4")
    if set(rows) != expected:
        missing = sorted(expected.difference(rows))
        raise ValueError(f"Missing {len(missing)} {product} fields in {grib}. First missing field: {missing[0]}")
    return rows


def write_shard(target, rows, keys, ids, grid_hash):
    np.savez_compressed(target,grid_hash=grid_hash,ids=ids,time=[k[0] for k in keys],
        lead=[k[1] for k in keys],variable=[int(k[2]=="wdir") for k in keys],values=[rows[k] for k in keys])


def compact(grib, day, product, ids, grid_hash, target, *, end=None):
    days = days_between(day, end or day)
    rows = extract_fields(grib, days, product, ids, grid_hash)
    write_shard(target, rows, sorted(rows), ids, grid_hash)


def missing_days(days, product, output, ids, grid_hash):
    missing = []
    for day in days:
        path = output / f"{day}-{product}.npz"
        if not path.exists():
            missing.append(day)
            continue
        keys = field_keys(day, product)
        with np.load(path) as shard:
            if (shard["grid_hash"].item() != grid_hash or not np.array_equal(ids, shard["ids"])
                    or shard["values"].shape != (len(keys), len(ids))
                    or not np.array_equal(shard["time"].astype("datetime64[m]"),
                                          np.array([k[0] for k in keys], dtype="datetime64[m]"))
                    or not np.array_equal(shard["lead"], [k[1] for k in keys])
                    or not np.array_equal(shard["variable"], [int(k[2] == "wdir") for k in keys])):
                raise ValueError(f"Invalid existing shard {path}")
    return missing


def retrieve(client, req, receipt, grib):
    # CDS jobs often outlive their client. Keep the remote ID beside each shard.
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            job = json.loads(receipt.read_text())
            if job["dataset"] != DATASET or job["request"] != req:
                raise ValueError(f"Saved CDS request differs from current options: {receipt}")
            remote = client.client.get_remote(job["request_id"])
        else:
            remote = client.retrieve(DATASET, req)
            job = dict(dataset=DATASET, request=req, request_id=remote.request_id)
            new = receipt.with_suffix(".tmp")
            new.write_text(json.dumps(job, indent=2)+"\n")
            new.replace(receipt)
    remote.download(str(grib))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=date.fromisoformat,default=date(2016,1,1))
    parser.add_argument("--end",type=date.fromisoformat,default=date(2020,12,31))
    parser.add_argument("--output",type=Path,default=HERE/"aligned/weather")
    parser.add_argument("--products",choices=("analysis","forecast"),nargs="+",default=("forecast",))
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--chunk-days",type=int,choices=range(1,32),default=7,
                        metavar="N",help="Maximum days per CDS request, within a calendar month (default: 7)")
    parser.add_argument("--grid",type=Path,default=HERE/"aligned_grid.json",help="Native grid ID manifest to extract")
    parser.add_argument("--from-grib",type=Path,help="Extract selected dates of one product from a local native GRIB")
    args=parser.parse_args()
    products = tuple(dict.fromkeys(args.products))
    if args.start>args.end or (args.from_grib and len(products)!=1):
        parser.error("Invalid date/product range")
    if args.from_grib and not args.from_grib.is_file():
        parser.error(f"Local GRIB not found: {args.from_grib}")
    grids=json.loads(args.grid.read_text())
    hashes={g["md5GridSection"] for g in grids.values()}
    if len(hashes)!=1: raise ValueError("Incompatible native grids")
    grid_hash=hashes.pop()
    ids=np.unique([i for g in grids.values() for i in g["flat_ids"]])
    client=None
    batches = [(args.start, args.end)] if args.from_grib else windows(args.start, args.end, args.chunk_days)
    for start, end in batches:
        for product in products:
            req = request(start, product, end=end) if args.from_grib is None else None
            if args.dry_run:
                print(DATASET, json.dumps(req) if req else f"{args.from_grib} {start}–{end} {product}")
                continue
            args.output.mkdir(parents=True,exist_ok=True)
            missing = missing_days(days_between(start, end), product, args.output, ids, grid_hash)
            if not missing:
                continue
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                grib=args.from_grib
                if grib is None:
                    import cdsapi
                    if client is None: client=cdsapi.Client(wait_until_complete=False, timeout=60, retry_max=3)
                    grib=Path(tmp)/"winds.grib"
                    label = str(start) if start == end else f"{start}_{end}"
                    retrieve(client, req, args.output / f"{label}-{product}.request.json", grib)
                rows = extract_fields(grib, missing, product, ids, grid_hash)
                stage = Path(tmp)/"shard.npz"
                for day in missing:
                    dest = args.output/f"{day}-{product}.npz"
                    write_shard(stage, rows, field_keys(day, product), ids, grid_hash)
                    stage.replace(dest)
                    print(dest, flush=True)


if __name__=="__main__": main()
