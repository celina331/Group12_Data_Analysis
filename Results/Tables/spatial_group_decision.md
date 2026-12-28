# Spatial group decision

**Decision: reliable spatial GroupKFold (unseen physical location) is NOT VALID.**

## Evidence
- 30 sensors, 453-553 observations each; 5 zones.
- Every sensor appears in 5 zones (a sensor is not tied to one zone).
- Latitude std: 0.692 in the whole data vs 0.692 inside a sensor (mean); longitude 0.522 vs 0.522. A fixed sensor would be about 0.
- Sensors with stable coordinates (std < 0.001 deg): 0 of 30.
- Mean share of other sensors whose coordinate box overlaps: 1.00; for zones: 1.00.

## Decision by candidate
- **sensor_node_id:** not a stable physical location, so unseen-sensor validation does NOT mean unseen physical station.
- **field_zone:** zones overlap geographically and share the same sensors, so unseen-zone validation does NOT guarantee unseen location or unseen sensors.

## Limitations and how we proceed
- We do not invent groups (e.g. from rounded coordinates).
- If GroupKFold by sensor_node_id / field_zone is still run in Step 11 (the assignment asks for it), it is reported only as "group-based validation", never as generalisation to unseen physical places.
- Temporal validation remains the main, trustworthy scenario for this dataset.
