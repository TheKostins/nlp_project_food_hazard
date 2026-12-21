"""Compare Swift decisions, replay evidence checks, and audit corpus conventions."""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np

from st1_common import ROOT, KEYS, dataset, dump, metrics, read, rows, targets
from st1_context import CONTEXT_REVIEW_DIRNAME, cache_path, verified
from st1_ensemble import table
from st1_review import HAZARD_REVIEW_DIRNAME, RARE, inputs, response_path
from st1_test import add_stack_arguments, export, resolve_test_dir


# Resolve only boundaries where the source convention is supported by train.
# A match is never sufficient to replace an unrelated high-confidence label.
PATTERNS = {
    "sulphites": r"\bsul(?:ph|f)ur dioxide\b",
    "jelly_choking": r"^(?=.*\bjell(?:y|ies)\b)(?=.*\bchok(?:e|ing)\b)",
    "industrial_colour": r"\b(?:illegal dye|rhodamine|sudan (?:i|1))",
    "official_chemical": r"reason for recall\s*/\s*advisory:\s*chemical",
    "packaging_fragment": r"packaging fault.{0,180}\b(?:glass|plastic|metal|fragment|foreign matter)\b",
}


def matches(row):
    text = " ".join((row["title"]+" "+row["text"]).casefold().split())
    return [name for name,pattern in PATTERNS.items() if re.search(pattern,text)]


def rules(train,dest):
    counts = {}
    for row in train:
        for cue in matches(row):
            for source in ("*",row["country"]):
                counts.setdefault((cue,source),Counter())[row[KEYS[0]]] += 1
    stats,active = [],{}
    for (cue,source),freq in sorted(counts.items()):
        winner,n = freq.most_common(1)[0]
        total = sum(freq.values())
        enabled = total>=5 and n/total>=.8
        if enabled:
            active[cue,source] = winner
        stats.append(dict(cue=cue,country=source,label=winner,count=n,total=total,enabled=enabled))
    table(dest/"precedents.csv",stats)
    return active


def restore(hazard_review_dir,records,prev,names):
    result = prev.copy()
    quotes = {}
    jobs = read(hazard_review_dir/"queue.json")
    for job in jobs:
        path = response_path(hazard_review_dir,job)
        if not path.exists():
            continue
        row = read(path)
        if row["status"]!="ok":
            continue
        obj = row["answer"]
        c = names[0].index(obj[KEYS[0]])
        i = job["i"]
        if job["uid"]!=records[i]["uid"]:
            raise ValueError("Hazard review row order changed")
        if not obj["ambiguous"] and c in job["candidates"] and verified(obj["hazard_evidence"],records[i]):
            result[i,0] = c
            quotes[i] = obj["hazard_evidence"].lower()
    return result,quotes


def policy(split,names,active,stack_dir,test_dir,hazard_review_dir,dest):
    rec,prev,h = inputs(split,names,stack_dir,test_dir)
    root = dest/split
    restored,quotes = restore(hazard_review_dir/split,rec,prev,names)
    out = {"previous":prev,"verified_hazard_review":restored}
    for k in ("rare","hazard","both","conservative"):
        with (root/f"{k}.csv").open(encoding="utf-8-sig",newline="") as fp:
            lines = list(csv.DictReader(fp))
        assert [r["index"] for r in lines]==[r[""] for r in rec]
        out[k] = targets(lines,names)
    changes = []
    guarded = prev.copy()
    precision = prev.copy()
    for job in read(root/"queue.json"):
        i = job["i"]
        r = rec[i]
        assert r["uid"]==job["uid"]
        if not job["review"][0]:
            continue
        response = read(cache_path(dest,split,job))
        old = names[0][prev[i,0]]
        choice = names[0][out["hazard"][i,0]]
        # Demand corroboration before adding a scarce class.
        if choice!=old and choice in RARE and h[i,names[0].index(choice)]<.5:
            if restored[i,0]!=out["hazard"][i,0]:
                choice = old
        reason = "swift" if choice!=old else "hold"
        votes = {}
        for cue in matches(r):
            label = active.get((cue,r["country"]),active.get((cue,"*")))
            if label and label in [names[0][x] for x in h[i].argsort()[-3:]]:
                votes[cue] = label
        if len(set(votes.values()))==1:
            choice = next(iter(votes.values()))
            reason = "+".join(votes)
        guarded[i,0] = names[0].index(choice)
        # Extra asymmetric decision rule. Permit a supported veto of a rare
        # prediction at medium confidence. Require direct evidence for entry.
        answer = response.get("answer",{})
        override = choice
        precision_reason = reason
        if not votes and old in RARE and answer.get(KEYS[0]) not in RARE and (
                answer.get("hazard_confidence","").lower() in ("medium","high")
                and verified(answer["hazard_evidence"],r)):
            c = names[0].index(answer[KEYS[0]])
            if c in h[i].argsort()[-3:]:
                override = names[0][c]
                precision_reason = "supported_rare_veto"
        if not votes and old not in RARE and i in quotes:
            label = names[0][restored[i,0]]
            explicit = {"packaging defect":r"\bpackaging defect\b",
                        "migration":r"\bmigration\b",
                        "food additives and flavourings":r"\bfood additives?\b"}
            if label in explicit and re.search(explicit[label],quotes[i]):
                override = label
                precision_reason = "verified_review_quote"
        precision[i,0] = names[0].index(override)
        changes.append(dict(uid=r["uid"],previous=old,swift=response.get("answer",{}).get(KEYS[0]),
                            guarded=choice,precision=override,basis=precision_reason,title=r["title"]))
    out["guarded"] = guarded
    out["guarded_product"] = np.column_stack([guarded[:,0],out["conservative"][:,1]])
    out["precision"] = precision
    out["precision_product"] = np.column_stack([precision[:,0],out["both"][:,1]])
    table(root/"audit.csv",changes)
    for k,p in out.items():
        export(root/f"{k}.csv",rec,names,p)
    return rec,out


def main():
    parser = argparse.ArgumentParser()
    add_stack_arguments(parser)
    parser.add_argument("--hazard-review-dir",type=Path)
    parser.add_argument("--context-review-dir",type=Path)
    args = parser.parse_args()
    stack_dir = args.stack_dir.resolve()
    test_dir = resolve_test_dir(args)
    hazard_review_dir = args.hazard_review_dir or stack_dir/HAZARD_REVIEW_DIRNAME
    dest = args.context_review_dir or stack_dir/CONTEXT_REVIEW_DIRNAME
    train,valid,names = dataset()
    active = rules(train,dest)
    runs = {s:policy(s,names,active,stack_dir,test_dir,hazard_review_dir,dest) for s in ("valid","test")}
    stats = []
    chosen = "precision_product"
    selected = {}
    for split,(rec,variants) in runs.items():
        gold = {r["uid"]:r for r in (valid if split=="valid" else rows("test"))}
        y = targets([gold[r["uid"]] for r in rec],names)
        before = variants["previous"]==y
        errors = []
        for k,p in variants.items():
            m = metrics(y,[np.eye(len(names[j]))[p[:,j]] for j in range(2)])
            fixed,spoiled = (~before&(p==y)).sum(0), (before&(p!=y)).sum(0)
            stats.append(dict(split=split,method=k,**m,h_fixed=fixed[0],h_spoiled=spoiled[0],
                              p_fixed=fixed[1],p_spoiled=spoiled[1]))
            print(split,k,round(m["st1"],6),fixed,spoiled)
            if k==chosen:
                selected[split] = m
                for j,key in enumerate(KEYS):
                    mask = p[:,0]==y[:,0] if j else np.ones(len(y),bool)
                    for c,label in enumerate(names[j]):
                        correct = (y[:,j]==c)&mask
                        assigned = (p[:,j]==c)&mask
                        n,b,tp = int(correct.sum()),int(assigned.sum()),int((correct&assigned).sum())
                        errors.append(dict(field=key,category=label,support=n,predicted=b,
                                           tp=tp,fp=b-tp,fn=n-tp,f1=2*tp/(n+b) if n+b else ""))
        table(dest/split/"selected_classes.csv",errors)
    table(dest/"comparison.csv",stats)
    dump(dest/"selected.json",dict(method=chosen,metrics=selected))
    records,variants = runs["test"]
    output = ROOT/"predictions"/"st1_final.csv"
    output.parent.mkdir(exist_ok=True)
    export(output,records,names,variants[chosen])


if __name__=="__main__":
    main()
