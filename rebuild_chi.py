"""Rebuild the committed historical inputs from three official tables (openpyxl required)."""
import argparse
import csv
import io
import re
from pathlib import Path
from urllib.request import urlopen
from openpyxl import load_workbook

SOURCES = {
    'mls.csv': 'https://www.e-stat.go.jp/stat-search/file-download?statInfId=000032189776&fileKind=1',
    'lfs.xlsx': 'https://www.e-stat.go.jp/en/stat-search/file-download?fileKind=0&statInfId=000031831358',
    'nominal.csv': 'https://www.esri.cao.go.jp/jp/sna/data/data_list/sokuhou/files/2026/qe263/tables/gaku-mg2631.csv',
}


def rebuild(cache, target):
    cache.mkdir(parents=True, exist_ok=True)
    for file, url in SOURCES.items():
        path = cache/file
        if not path.exists():
            with urlopen(url, timeout=120) as response:
                raw = response.read()
            path.write_bytes(raw)
    labor = {}
    with (cache/'mls.csv').open(encoding='cp932',newline='') as f:
        for r in csv.DictReader(f):
            if (r['種別'],r['産業分類'].strip(),r['規模'],r['就業形態']) != ('実数','TL','T','0') or not r['月'].isdigit():
                continue
            k = int(r['年']),int(r['月'])
            if (2000,1) <= k <= (2026,6):
                if k in labor: raise ValueError(f'Duplicate labour observation {k}')
                labor[k] = int(r['現金給与総額']),float(r['総実労働時間'])
    book = load_workbook(cache/'lfs.xlsx',read_only=True,data_only=True)
    rows = list(book['原数値'].values)
    book.close()
    emp = {}
    col = next(r.index('Employee') for r in rows if 'Employee' in r)
    # Jan has a Japanese era label. February of each 12-month block has the Gregorian year.
    for i,r in enumerate(rows):
        if r[2]!='Jan.' or i+1>=len(rows): continue
        year = rows[i+1][0]
        if not isinstance(year,int) or not 2000<=year<=2026: continue
        for month,row in enumerate(rows[i:i+12],1):
            if (year,month)>(2026,6): break
            if row[1]!=f'{month}月': raise ValueError(f'Unexpected month {year}/{month}')
            emp[year,month] = float(row[col])*10000
    cons = {}
    with (cache/'nominal.csv').open(encoding='cp932',newline='') as f:
        for r in csv.reader(f):
            if 'Consumption ofHouseholds' in r: ci=r.index('Consumption ofHouseholds')
            m=re.fullmatch(r'(?:(\d{4})/\s*)?(1|4|7|10)-\s*\d+\.',r[0].strip()) if r else None
            if m:
                if m[1]: year=int(m[1])
                cons[year,(int(m[2])-1)//3+1]=round(float(r[ci].replace(',',''))*1e9)
    out=io.StringIO()
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['Date','Hours_Worked','Cash_Earnings_Yen','Employees','Household_Consumption_Yen'])
    for year in range(2000,2027):
        for q in range(1,5):
            if (year,q)>(2026,2): break
            keys=[(year,m) for m in range(3*q-2,3*q+1)]
            earnings=sum(labor[k][0] for k in keys)
            hours=round(sum(labor[k][1] for k in keys),1)
            employees=round(sum(emp[k] for k in keys)/3,3)
            consumption=cons[year,q]
            if min(earnings,hours,employees,consumption)<=0: raise ValueError(f'Invalid {year}Q{q}')
            w.writerow([f'{year}Q{q}',hours,earnings,employees,consumption])
    target.write_text(out.getvalue(),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('chi_cache'))
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'sources/chi_quarterly.csv')
    args=p.parse_args()
    rebuild(args.cache,args.output)
