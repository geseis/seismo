import json
import os
import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.signal.cross_correlation import correlate_template

client = Client("KNMI")
now = UTCDateTime()
cutoff_30d = now - (30 * 86400)

# 1. Load existing micro-events archive (or seed with confirmed 2016–2026 events)
micro_file = "micro.json"
if os.path.exists(micro_file):
  with open(micro_file, "r", encoding="utf-8") as f:
    micro_events = json.load(f)
else:
  micro_events = [
      {"time": "2026-12-06T01:17:00", "type": "Micro", "mag": "0.6", "info": "Micro seismic activity"},
      {"time": "2026-05-21T13:10:19", "type": "Micro", "mag": "0.5", "info": "Micro seismic activity"},
      {"time": "2025-02-27T10:37:08", "type": "Micro", "mag": "0.4", "info": "Micro seismic activity"},
      {"time": "2024-02-03T05:14:03", "type": "Micro", "mag": "0.5", "info": "Micro seismic activity"},
      {"time": "2016-03-27T03:44:39", "type": "Micro", "mag": "0.4", "info": "Micro seismic activity"},
  ]

# 2. Scan last 24h on J01 + MDMR for new micro-events
try:
  t_ref = UTCDateTime("2026-12-06T01:16:05")
  st_t = client.get_waveforms("NL", "J01,MDMR", "*", "*Z", t_ref, t_ref + 6.0)
  st_d = client.get_waveforms("NL", "J01,MDMR", "*", "*Z", now - 86400, now)
  for s in (st_t, st_d):
    s.merge(method=1, fill_value="interpolate")
    s.detrend("demean")
    s.filter("bandpass", freqmin=2.0, freqmax=20.0, corners=4)

  ccs = []
  for sta in ["J01", "MDMR"]:
    tr_t, tr_d = st_t.select(station=sta)[0], st_d.select(station=sta)[0]
    if tr_d.stats.sampling_rate != tr_t.stats.sampling_rate:
      tr_d.resample(tr_t.stats.sampling_rate)
    cc = correlate_template(tr_d.data, tr_t.data, mode="valid", normalize="full")
    ccs.append(np.nan_to_num(cc, nan=0.0))

  net_cc = np.mean([c[:min(len(ccs[0]), len(ccs[1]))] for c in ccs], axis=0)
  best_idx = int(np.argmax(net_cc))
  best_cc = float(net_cc[best_idx])

  if best_cc >= 0.35:
    tr0, tr_t0 = st_d.select(station="J01")[0], st_t.select(station="J01")[0]
    det_t = tr0.stats.starttime + (best_idx / tr0.stats.sampling_rate)
    seg = tr0.data[best_idx : best_idx + len(tr_t0.data)]
    est_m = round(1.4 + float(np.log10(max(np.max(np.abs(seg)) / np.max(np.abs(tr_t0.data)), 1e-9))), 1)
    if not any(abs(UTCDateTime(e["time"]) - det_t) < 30 for e in micro_events) and est_m >= -0.2:
      micro_events.append({
          "time": det_t.strftime("%Y-%m-%dT%H:%M:%S"),
          "type": "Micro",
          "mag": f"{est_m:.1f}",
          "info": "Micro seismic activity",
      })
except Exception as e:
  print("Micro scan note:", e)

micro_events.sort(key=lambda x: x["time"], reverse=True)
with open(micro_file, "w", encoding="utf-8") as f:
  json.dump(micro_events, f, indent=2)

# 3. Build events.json containing only events from the last 30 days
recent_events = [e for e in micro_events if UTCDateTime(e["time"]) >= cutoff_30d]

try:
  cat = client.get_events(
      latitude=52.782,
      longitude=5.039,
      maxradius=0.14,  # ~15 km
      starttime=cutoff_30d,
  )
  for ev in cat:
    orig = ev.preferred_origin() or ev.origins[0]
    mag = ev.preferred_magnitude() or ev.magnitudes[0]
    ev_id = str(ev.resource_id).split("/")[-1]
    recent_events.append({
        "time": orig.time.strftime("%Y-%m-%dT%H:%M:%S"),
        "type": "KNMI",
        "mag": f"{mag.mag:.1f}",
        "info": f"{ev_id} (Depth {orig.depth / 1000.0:.1f} km)",
    })
except Exception as e:
  print("KNMI catalog note:", e)

recent_events.sort(key=lambda x: x["time"], reverse=True)
with open("events.json", "w", encoding="utf-8") as f:
  json.dump(recent_events, f, indent=2)
