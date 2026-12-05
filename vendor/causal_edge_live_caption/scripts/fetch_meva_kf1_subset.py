"""Select labeled MEVA ground-camera sources across buildings and days."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import subprocess
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

import yaml
from scratch_caption.common import atomic_json, read_json

BUCKET="https://mevadata-public-01.s3.amazonaws.com"
ROOT=Path("data/meva_kf1_metadata")
LABELS={
 "person_carries_heavy_object":"A person carries an object.",
 "person_closes_facility_door":"A person closes a door.",
 "person_opens_facility_door":"A person opens a door.",
 "person_enters_scene_through_structure":"A person enters through an opening.",
 "person_exits_scene_through_structure":"A person leaves through an opening.",
 "person_picks_up_object":"A person picks up an object.",
 "person_puts_down_object":"A person puts down an object.",
 "person_transfers_object":"A person hands an object to another person.",
 "person_sits_down":"A person sits down.",
 "person_stands_up":"A person stands up.",
 "person_talks_to_person":"Two people talk to each other.",
 "person_talks_on_phone":"A person talks on a phone.",
 "person_texts_on_phone":"A person uses a phone.",
 "person_reads_document":"A person reads a document.",
 "person_interacts_with_laptop":"A person uses a laptop.",
 "person_enters_vehicle":"A person gets into a vehicle.",
 "person_exits_vehicle":"A person gets out of a vehicle.",
 "person_opens_vehicle_door":"A person opens a vehicle door.",
 "person_closes_vehicle_door":"A person closes a vehicle door.",
 "person_loads_vehicle":"A person loads an object into a vehicle.",
 "person_unloads_vehicle":"A person takes an object out of a vehicle.",
 "person_rides_bicycle":"A person rides a bicycle.",
}


def activities(path):
    for row in yaml.safe_load(path.read_text(encoding="utf8")):
        act=row.get("act")
        if not act or act.get("src_status","good")!="good":
            continue
        for name,value in act["act2"].items():
            if name not in LABELS or value<=0:
                continue
            for i, interval in enumerate(act["timespan"]):
                low, high=map(int,interval["tsr0"])
                if low>=0 and high-low>=8:
                    yield name, low, high, f'{act["id2"]}_{i}'


def fetch_annotations():
    if not (ROOT/".git").exists():
        subprocess.run(["git","clone","--depth","1","--filter=blob:none","--no-checkout",
                        "https://gitlab.kitware.com/meva/meva-data-repo.git",str(ROOT)],check=True)
    def git(*args):
        return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()
    commit=git("rev-parse","HEAD")
    grouped=defaultdict(list)
    for path in git("ls-tree","-r","--name-only","HEAD").splitlines():
        if "/kitware-meva-training/" in path and path.endswith(".activities.yml"):
            day=path.split("/")[-3]
            if day!="2018-03-07":
                grouped[day].append(path)
    rng=random.Random(20)
    chosen=[]
    for paths in (grouped[day] for day in sorted(grouped)):
        rng.shuffle(paths)
        chosen.extend(paths[:24])
    folder=ROOT/"activities"
    folder.mkdir(exist_ok=True)
    base=f"https://gitlab.kitware.com/meva/meva-data-repo/-/raw/{commit}"
    def fetch(path):
        target=folder/Path(path).name
        if not target.is_file():
            with urlopen(f"{base}/{path}",timeout=20) as response:
                payload=response.read()
            if not isinstance(yaml.safe_load(payload),list):
                raise ValueError(f"Unexpected MEVA YAML: {path}")
            target.write_bytes(payload)
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(fetch,chosen))
    return commit


def object_list():
    token=None
    result={}
    while True:
        query={"list-type":"2","prefix":"drops-123-r13/"}
        if token:
            query["continuation-token"]=token
        with urlopen(f"{BUCKET}/?{urlencode(query)}",timeout=30) as resp:
            tree=ElementTree.fromstring(resp.read())
        for row in tree.findall("{*}Contents"):
            key=row.findtext("{*}Key")
            result[key]=int(row.findtext("{*}Size"))
        token=tree.findtext("{*}NextContinuationToken")
        if not token:
            return result


def choose():
    objects=object_list()
    pool=defaultdict(list)
    for label in sorted((ROOT/"activities").glob("*.activities.yml")):
        stem=label.name.removesuffix(".activities.yml")
        day=stem.split(".")[0]
        hour=stem.split(".")[1].split("-")[0]
        key=f"drops-123-r13/{day}/{hour}/{stem}.r13.avi"
        size=objects.get(key,0)
        counts=Counter(act[0] for act in activities(label))
        if not 0<size<=165_000_000 or len(counts)<2:
            continue
        _,camera=stem.rsplit(".",2)[-2:]
        location=stem.split(".")[-2]
        pool[day].append((dict(key=key,size=size,label=label.name,camera=camera,location=location,
                               day=day,video_id=stem),counts))
    selected=[]
    for day,rows in sorted(pool.items()):
        seen=Counter()
        places=Counter()
        cameras=set()
        limit=4 if day in {"2018-03-13","2018-03-15"} else 5
        while rows and sum(places.values())<limit:
            row,counts=max(rows,key=lambda r:(r[0]["camera"] not in cameras,
                sum(1/(1+seen[k]) for k in r[1])/(1+places[r[0]["location"]]*.3),
                -r[0]["size"]))
            rows.remove((row,counts))
            seen.update(counts)
            places[row["location"]]+=1
            cameras.add(row["camera"])
            split={"2018-03-13":"validation","2018-03-15":"test"}.get(day,"train")
            selected.append(dict(row,split=split,activities=dict(counts)))
    return selected


def main():
    meta=ROOT/"selected.json"
    if meta.exists():
        selected=read_json(meta)["videos"]
    else:
        commit=fetch_annotations()
        selected=choose()
        if not selected:
            raise ValueError("No annotated MEVA source videos")
        atomic_json(meta,dict(videos=selected,license="CC BY 4.0",annotation_commit=commit))
    print(len(selected),sum(r["size"] for r in selected),flush=True)
    folder=ROOT/"videos"
    folder.mkdir(exist_ok=True)
    def fetch(row):
        dest=folder/Path(row["key"]).name
        if not dest.exists() or dest.stat().st_size!=row["size"]:
            tmp=dest.with_suffix(".part")
            cmd=["curl.exe","-fsSL","--retry","2","--max-time","130","-o",str(tmp),f'{BUCKET}/{row["key"]}']
            subprocess.run(cmd,check=True)
            if tmp.stat().st_size!=row["size"]:
                raise OSError(f"Unexpected MEVA size: {dest}")
            tmp.replace(dest)
        print("MEVA",row["split"],dest.name,flush=True)
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(fetch,selected))


if __name__ == "__main__":
    main()
