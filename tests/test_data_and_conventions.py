import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def get_rows():
    with (ROOT/'data/raw/turkiye_gender_higher_education_2008_2025.csv').open() as f:return list(csv.DictReader(f))

def test_observations():
    d=get_rows()
    assert len(d)==18
    assert [int(x['year']) for x in d]==list(range(2008,2026))
    assert float(d[0]['female_rate'])==4.6
    assert float(d[-1]['female_rate'])==16.8
    assert float(d[0]['male_rate'])==7.1
    assert float(d[-1]['male_rate'])==17.3

def test_gap_and_drift():
    d=get_rows()
    assert all(abs(float(x['male_rate'])-float(x['female_rate'])-float(x['gender_gap_pp']))<1e-9 for x in d)
    gap0=float(d[0]['gender_gap_pp']);gap_last=float(d[-1]['gender_gap_pp'])
    assert abs((gap_last+(2028-2025)*(gap_last-gap0)/17)-0.1470588235294)<1e-9

def test_rolling_pairs():
    counts=[min(3,2025-origin) for origin in range(2017,2025)]
    assert counts==[3,3,3,3,3,3,2,1]
    assert sum(counts)==21
