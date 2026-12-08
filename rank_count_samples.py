"""Select leaf-tip examples using per-image absolute count errors."""
import argparse
import csv
from pathlib import Path


def load(path):
    counts = {}
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['image_id'] if 'image_id' in row else Path(row['image']).with_suffix('').as_posix()
            count = int(row['pred_count'] if 'pred_count' in row else row['count'])
            if key in counts or count < 0:
                raise ValueError(f'Invalid or duplicate count for {key}: {path}')
            counts[key] = count
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cgtipnet',type=Path,required=True)
    p.add_argument('--baselines',nargs='+',metavar='NAME=CSV',required=True)
    p.add_argument('--gt',type=Path,required=True,help='PointAnnotations directory: one x y point per line')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--top',type=int,default=8)
    p.add_argument('--worst',type=int,default=3)
    a = p.parse_args()
    if min(a.top,a.worst)<1:
        p.error('top and worst must be positive')
    ours = load(a.cgtipnet)
    models = {}
    for item in a.baselines:
        label, sep, path = item.partition('=')
        if not sep or not label or not path or label in models:
            p.error('Supply unique NAME=CSV entries')
        counts = load(Path(path))
        if counts.keys() != ours.keys():
            raise ValueError(f'{label}: sample IDs differ from CGTipNet')
        models[label] = counts
    if not ours:
        raise ValueError('No predicted samples')
    rows = []
    for key,count in ours.items():
        if Path(key).is_absolute() or '..' in Path(key).parts:
            raise ValueError(f'Invalid sample ID: {key}')
        path = a.gt/(key+'.txt')
        gt = 0
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                x,y = map(float,line.split())
                gt += 1
        error = abs(count-gt)
        errors = {label: abs(counts[key]-gt) for label,counts in models.items()}
        worst = sorted(errors,key=lambda label: (-errors[label],label))[:a.worst]
        gap = sum(errors[label] for label in worst)/len(worst)-error
        rows.append((key,gt,count,error,gap,worst,errors))
    rows.sort(key=lambda r:(-r[4],r[3],r[0]))
    chosen = [r for r in rows if r[4]>0][:a.top]
    a.output.mkdir(parents=True,exist_ok=False)
    with (a.output/'ranking.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample','gt','cgtipnet_count','cgtipnet_abs_error','advantage','worst_models',
                         *[col for name in models for col in (name+'_count',name+'_abs_error')]])
        for key,gt,count,error,gap,worst,errors in rows:
            writer.writerow([key,gt,count,error,gap,';'.join(worst),
                             *[v for name in models for v in (models[name][key],errors[name])]])
    (a.output/'selected.txt').write_text(''.join(r[0]+'\n' for r in chosen),encoding='utf-8')
    for i,label in enumerate(models,1):
        path = a.output/f'model_{i:02d}_selected.txt'
        path.write_text(''.join(r[0]+'\n' for r in chosen if label in r[5]),encoding='utf-8')
        print(f'{path.name}: {label}')
    print(f'Selected {len(chosen)} / {len(rows)}')


if __name__=='__main__':
    main()
