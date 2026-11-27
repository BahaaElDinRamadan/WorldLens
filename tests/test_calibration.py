"""Calibration math/provenance tests; no inference."""
import csv
import numpy as np
import pytest
from PIL import Image
from scripts.calibrate_depth import summarize,prepare_photo,FIELDS
from scripts.probe_distance import append_row,make_row


def rows(scale=1.2):
    return [dict(source='phone',label='chair',true_m=b,z_server_m=b*.8,z_raw_m=b*.8/scale,
                 depth_scale=scale,device='phone',generation=1,captured_at=f'{b}-{i}',box_cx_frac=0)
            for b in (1,2,3,5) for i in range(3)]


def test_calibration_recommends_total_not_residual_scale():
    report=summarize(rows(),65)
    assert report['calibration_ready']
    assert report['suggested_scale_median_true_over_estimate']==1.5


def test_twelve_at_one_distance_not_enough():
    data=rows()[:3]*4
    assert not summarize(data,65)['calibration_ready']


@pytest.mark.parametrize('change',['unknown_scale','offcenter','mixed_camera','inconsistent','nan','duplicates'])
def test_bad_calibration_not_eligible(change):
    data=rows()
    if change=='unknown_scale':
        for r in data:r.pop('z_raw_m');r.pop('depth_scale')
    if change=='offcenter':data[0]['box_cx_frac']=.3
    if change=='mixed_camera':data[0]['device']='other-phone'
    if change=='inconsistent':data[-1]['z_raw_m']=100
    if change=='nan':data[0]['true_m']='nan'
    if change=='duplicates':
        for r in data:r['captured_at']='same'
    assert not summarize(data,65)['calibration_ready']


def test_photo_boxes_rescaled_in_oriented_coordinates(monkeypatch):
    from server import imaging
    monkeypatch.setattr(imaging,'inspect',lambda im:(100,120,None,'accepted'))
    monkeypatch.setattr(imaging,'enhance',lambda im,b:(im,False))
    source=Image.new('RGB',(1920,1440))
    image,box=prepare_photo(source,[200,100,1200,1000])
    assert image.size==(960,720) and box==[100,50,600,500]
    source=Image.new('RGB',(1440,1920));source.getexif()[274]=6
    image,box=prepare_photo(source,[200,100,1200,1000])
    assert image.size==(960,720) and box==[100,50,600,500]


def test_rejected_photo_not_analyzed(monkeypatch):
    monkeypatch.setattr('server.imaging.inspect',lambda im:(0,120,None,'blur'))
    with pytest.raises(ValueError,match='blur'):prepare_photo(Image.new('RGB',(100,100)))


def test_duplicate_probe_not_appended(tmp_path):
    row={k:'' for k in FIELDS}
    row.update(device='phone',generation=0,captured_at=123)
    target=tmp_path/'readings.csv'
    append_row(target,row)
    with pytest.raises(ValueError,match='Duplicate'):append_row(target,row)
    assert len(list(csv.DictReader(target.open())))==1
