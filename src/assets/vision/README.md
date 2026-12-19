<!-- Author: David Li, SISHK -->

# Local reference gallery

`reference_gallery.npz` + `manifest.json` are **MobileCLIP2-S2** embeddings of
the reference photos in `sample_photos/HK`, `sample_photos/Lamps`, `sample_photos/bus`,
`sample_photos/Ocean Promenade` and `sample_photos/Toilet`. Only the embeddings and labels are bundled;
the source photos are not copied into the app assets.

- City/skyline references are used to say “This looks like Hong Kong: …” before
  the VLM describes a cityscape.
- Lamp and bus-stop references are compared before the app calls a yellow pole
  a bus stop.
- Ocean Promenade references are compared with HK street/road references so a
  waterfront path is not labelled a road.
- Toilet references (`kind: "toilet"`) anchor the local room classifier so a
  bathroom is not described as a kitchen; other room types use MobileCLIP2-S2
  text prompts in `adapters/models/rooms.py`.
- The gallery is a nearest-neighbour check, not a trained classifier. It can be
  wrong; it abstains when the score is weak.

Regenerate after replacing the photos or swapping MobileCLIP2 (the manifest
records the model name):

```bash
python tools/build_reference_gallery.py
```

**Licence note:** the source photos are user-provided. Verify their licences
before redistributing the gallery embeddings; the embeddings are derived from
those photos. The app itself does not redistribute the originals.
