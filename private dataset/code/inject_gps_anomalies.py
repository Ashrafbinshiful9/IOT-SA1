from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(r'C:\Users\ASUS TUF F16\Desktop\ephin sa1')
SOURCE = BASE / 'private data' / 'output' / 'private_gps_features_for_models.csv'
OUT = BASE / 'cybersecurity' / 'output'
OUT.mkdir(parents=True, exist_ok=True)
R = 6371000.0
rng = np.random.default_rng(42)
cols = ['recording_id','segment_id','point_index','timestamp_utc','latitude','longitude','elevation_m','_original_row_id']
d = pd.read_csv(SOURCE, usecols=cols)
d['timestamp_utc'] = pd.to_datetime(d.timestamp_utc, utc=True, format='mixed')
d = d.sort_values(['recording_id','segment_id','timestamp_utc','point_index']).reset_index(drop=True)
keys = ['recording_id','segment_id']

def features(frame):
    g = frame.groupby(keys, sort=False)
    dt = g.timestamp_utc.diff().dt.total_seconds()
    lat = np.radians(frame.latitude); lon = np.radians(frame.longitude)
    prevlat = np.radians(g.latitude.shift()); prevlon = np.radians(g.longitude.shift())
    a = np.sin((lat-prevlat)/2)**2 + np.cos(prevlat)*np.cos(lat)*np.sin((lon-prevlon)/2)**2
    dist = 2*R*np.arcsin(np.sqrt(np.clip(a,0,1)))
    valid = dt.gt(0)&dt.le(300)
    speed = (dist/dt*3.6).where(valid)
    frame['time_delta_sec'] = dt
    frame['distance_m'] = dist.where(valid)
    frame['speed_kmh'] = speed
    frame['acceleration_mps2'] = (speed.groupby([frame[k] for k in keys]).diff()/3.6/dt).where(valid)
    frame['bearing_deg'] = (np.degrees(np.arctan2(np.sin(lon-prevlon)*np.cos(lat), np.cos(prevlat)*np.sin(lat)-np.sin(prevlat)*np.cos(lat)*np.cos(lon-prevlon)))+360)%360
    frame['bearing_deg'] = frame.bearing_deg.where(valid & dist.gt(0))
    frame['rolling_speed_kmh'] = speed.groupby([frame[k] for k in keys]).transform(lambda s:s.rolling(5,min_periods=2).mean())
    frame['recording_gap_flag'] = dt.gt(300)
    frame['invalid_time_difference_flag'] = dt.le(0)
    frame['gps_jump_flag'] = speed.gt(160)
    return frame

d = features(d)
g = d.groupby(keys,sort=False)
# Both adjacent edges must be valid and below the review threshold.
ok = d.speed_kmh.between(0,120) & g.speed_kmh.shift(-1).between(0,120)
eligible = np.flatnonzero(ok.to_numpy())
target = int(len(eligible)*0.01)
blocked = np.zeros(len(d),dtype=bool)
chosen=[]
for i in rng.permutation(eligible):
    if len(chosen)>=target: break
    if blocked[i]: continue
    chosen.append(i)
    blocked[max(0,i-6):min(len(d),i+7)] = True
idx=np.array(chosen,dtype=int)
# Preserve an untouched baseline in a separate file.
d.to_csv(OUT/'anomaly_baseline.csv',index=False)
# Synthetic offline coordinate perturbations only.
lat=np.radians(d.loc[idx,'latitude'].to_numpy()); lon=np.radians(d.loc[idx,'longitude'].to_numpy())
meters=rng.uniform(500,2000,len(idx)); angle=rng.uniform(0,2*np.pi,len(idx)); delta=meters/R
newlat=np.arcsin(np.sin(lat)*np.cos(delta)+np.cos(lat)*np.sin(delta)*np.cos(angle))
newlon=lon+np.arctan2(np.sin(angle)*np.sin(delta)*np.cos(lat),np.cos(delta)-np.sin(lat)*np.sin(newlat))
d.loc[idx,'latitude']=np.degrees(newlat)
d.loc[idx,'longitude']=(np.degrees(newlon)+180)%360-180
d['is_injected_anomaly']=0
d.loc[idx,'is_injected_anomaly']=1
d['anomaly_type']='unmodified'
d.loc[idx,'anomaly_type']='position_jump'
d['injected_displacement_m']=0.0
d.loc[idx,'injected_displacement_m']=meters
d['affected_edge']=0
d.loc[idx,'affected_edge']=1
d.loc[idx+1,'affected_edge']=1
d=features(d)
d.to_csv(OUT/'synthetic_gps_anomalies.csv',index=False)
report={'total_observations':len(d),'eligible_observations':len(eligible),'target_injections':target,'actual_injections':len(idx),'injection_pct_of_eligible':100*len(idx)/max(1,len(eligible)),'affected_edges':int(d.affected_edge.sum()),'seed':42}
pd.DataFrame([report]).to_csv(OUT/'anomaly_injection_report.csv',index=False)
print('ANOMALY INJECTION COMPLETE')
for k,v in report.items(): print(f'{k}: {v}')
print('Output:',OUT)
