<!-- Author: David Li, SISHK -->

# Bundled navigation graph

`hk_central.json` is a pedestrian graph derived from **OpenStreetMap** data
around Central, Hong Kong.

- **Attribution:** © OpenStreetMap contributors.
- **Licence:** Open Database License (ODbL) 1.0. If you redistribute this file
  or a modified database, keep the attribution and share under the same terms.
- **Snapshot:** see `source_timestamp` in the JSON.
- **Coverage:** footways, pedestrian streets, steps, crossings and walkable
  streets within approximately
  `22.2790,114.1540` to `22.2860,114.1660`.
- **Places:** curated from OSM POIs plus known station exits; each place snaps
  to the nearest graph node (`snap_m` records the distance).
- **Lift:** one accessibility connector for a real OSM elevator near IFC. It is
  not a complete indoor floor plan.

## Regenerating

Fetch the raw Overpass data once (the runtime never calls the network):

```overpass
[out:json][timeout:60];
way["highway"~"footway|pedestrian|steps|path|living_street|residential|service|unclassified|tertiary|secondary|primary"](22.2790,114.1540,22.2860,114.1660);
out body;
>;
out skel qt;
```

```overpass
[out:json][timeout:30];
(
  node["railway"="subway_entrance"](22.2790,114.1540,22.2860,114.1660);
  node["highway"="elevator"](22.2790,114.1540,22.2860,114.1660);
  node["shop"~"convenience|supermarket"](22.2790,114.1540,22.2860,114.1660);
);
out center;
```

Then:

```bash
python tools/build_osm_graph.py \
  --ways raw/central_ways.json \
  --pois raw/central_pois.json \
  --out src/assets/navigation/hk_central.json
```

The generator merges coincident OSM nodes, contracts degree-2 shape points,
keeps the largest connected component, snaps curated places, and writes the
attribution/licence fields. Review place snapping and route distances after
regenerating; OSM changes.
