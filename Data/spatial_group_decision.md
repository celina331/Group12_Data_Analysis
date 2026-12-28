# Spatial group decision

Decision: spatial GroupKFold NOT run.

## Justification
- sensor_node_id: a group appears in several zones; only 0/30 groups have stable coordinates; 30/30 groups overlap spatially
- field_zone: 5/5 groups overlap spatially

A group is accepted only if it is a stable physical unit (one zone, stable coordinates, no spatial overlap, enough groups and rows). Groups are not fabricated.

## Limitations
Location belongs to each reading, not to the sensor ID, so no unseen-location score can be reported. Temporal validation (step 7) is the main scenario.
