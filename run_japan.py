"""Run the Japan calibration. See JAPAN.md for definitions and sources."""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from estimate_history import estimate, load

API = 'https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=json&lang=en&'
SOURCES = {
    'm2.json': API+'db=MD02&code=MAM1NAM2M2MO&startDate=200304&endDate=202606',
    'esri.csv': 'https://www.esri.cao.go.jp/jp/sna/data/data_list/sokuhou/files/2026/qe263/tables/gaku-jk2631.csv',
}
BASE = '2026Q1'
FIELDS = ['Date','Money_Stock','Expected_Inflation_QoQ_pct','Real_Investment',
          'Hours_Worked','Cash_Earnings_Yen','Employees','Household_Consumption_Yen']


def build(folder, master, eta, available):
    if not math.isfinite(available) or not 0 < available <= 24:
        raise ValueError('Available hours must be positive and at most 24')
    rows = load(master)
    src = folder/'sources'
    src.mkdir(parents=True, exist_ok=True)
    for name,url in SOURCES.items():
        path = src/name
        if not path.exists():
            with urlopen(url, timeout=60) as resp:
                raw = resp.read()
            tmp = path.with_suffix('.part')
            tmp.write_bytes(raw)
            tmp.replace(path)

    def series(name,code):
        obj = json.loads((src/name).read_text(encoding='utf-8-sig'))
        data = obj['RESULTSET'][0]
        if obj['STATUS'] != 200 or data['SERIES_CODE'] != code:
            raise ValueError(f'Unexpected source: {name}')
        v = data['VALUES']
        return zip(v['SURVEY_DATES'], v['VALUES'])

    extra = {q:{} for q in rows}
    months = defaultdict(dict)
    for date,val in series('m2.json','MAM1NAM2M2MO'):
        y,m = divmod(int(date),100)
        if val is not None:
            months[f'{y}Q{(m-1)//3+1}'][m] = float(val)
    for q,values in months.items():
        if q in extra and len(values)==3:
            extra[q]['Money_Stock'] = sum(values.values())/3
    inflation = load(Path(__file__).resolve().parent/'sources'/'Expected_Inflation_Quarterly.csv')
    for q, row in inflation.items():
        y, quarter = map(int, q.split('Q'))
        key = f'{y+(quarter==4)}Q{quarter%4+1}'
        if key in extra:
            annual = float(row['Expected_Inflation_1Y'])
            extra[key]['Expected_Inflation_QoQ_pct'] = 100*((1+annual/100)**0.25-1)
    with (src/'esri.csv').open(encoding='cp932',newline='') as f:
        table = list(csv.reader(f))
    headers = next(r for r in table if 'Private Non-Resi.Investment' in r)
    year = None
    for r in table:
        m = re.fullmatch(r'(?:(\d{4})/\s*)?(1|4|7|10)-\s*\d+\.', r[0].strip()) if r else None
        if not m:
            continue
        year = m[1] or year
        q = f'{year}Q{(int(m[2])-1)//3+1}'
        if q in extra:
            for field,col in [('Real_Investment','Private Non-Resi.Investment')]:
                extra[q][field] = float(r[headers.index(col)].replace(',',''))
            if q==BASE and abs(float(rows[q]['Real_GDP'])-
                    float(r[headers.index('GDP(Expenditure Approach)')].replace(',','')))>1:
                raise ValueError('Reference GDP units/vintage differ from ESRI; check scaling.')
    labor_path = Path(__file__).resolve().parent/'sources'/'chi_quarterly.csv'
    for q, data in load(labor_path).items():
        if q in extra:
            extra[q].update(data)
    merged = {q:{**r, **{k:str(v) for k,v in extra[q].items()}} for q,r in rows.items()}
    out = estimate(merged,BASE,eta,None,'CPI',available)
    if any(out[k].get('estimate') is None for k in ['lam','A2','chi']):
        raise ValueError('Incomplete calibration. Inspect dates and source data.')
    out['available_hours_per_day'] = available
    results = folder/'calibration_output'
    results.mkdir(exist_ok=True)
    with (results/'extra_quarterly.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(dict(Date=q,**v) for q,v in sorted(extra.items()))
    (results/'parameters.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--master',type=Path,help='Default: BOJ_Master_Dataset.csv or Dataset.zip in folder')
    p.add_argument('--eta',type=float,default=7)
    p.add_argument('--hours',type=float,default=16)
    a = p.parse_args()
    master = a.master or next((a.folder/n for n in ['BOJ_Master_Dataset.csv','Dataset.zip']
                               if (a.folder/n).is_file()),None)
    if not master:
        p.error('Place BOJ_Master_Dataset.csv or Dataset.zip in the project folder.')
    print(json.dumps(build(a.folder,master,a.eta,a.hours),indent=2))
